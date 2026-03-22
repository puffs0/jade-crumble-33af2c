from collections import OrderedDict, deque
from typing import Dict, List, Optional, Tuple, Any
import json
import numpy as np
import time
import hashlib
import os
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

# Load .env file if exists
try:
    from dotenv import load_dotenv
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path)
except ImportError:
    pass  # python-dotenv not installed, skip

# Try importing python-osc, but don't fail if missing (though we checked it exists)
try:
    from pythonosc import udp_client
    OSC_AVAILABLE = True
except ImportError:
    OSC_AVAILABLE = False

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


class DoubaoVerifier:
    """
    Secondary verification module using Doubao Large Model API.
    """
    def __init__(self, cfg: dict, logger: logging.Logger):
        self.logger = logger
        llm_cfg = cfg.get("fusion", {}).get("llm", {})
        self.enabled = bool(llm_cfg.get("enabled", False))

        if self.enabled and not REQUESTS_AVAILABLE:
            self.logger.warning("Requests library not found, disabling LLM verification.")
            self.enabled = False

        if not self.enabled:
            return

        # Support API key from environment variable (more secure)
        # Priority: env var > config file
        self.api_base = os.environ.get("DOUBAO_API_BASE", llm_cfg.get("api_base", "https://ark.cn-beijing.volces.com/api/v3"))
        self.api_key = os.environ.get("DOUBAO_API_KEY", llm_cfg.get("api_key", ""))
        self.model_name = os.environ.get("DOUBAO_MODEL_NAME", llm_cfg.get("model_name", "doubao-pro-4k"))

        # Warn if using hardcoded credentials
        if not os.environ.get("DOUBAO_API_KEY") and llm_cfg.get("api_key"):
            self.logger.warning("API key is hardcoded in config. Consider using DOUBAO_API_KEY environment variable for better security.")

        self.window_sec = int(llm_cfg.get("context_window_sec", 10))
        self.concurrency = int(llm_cfg.get("concurrency", 2))
        self.cache_file = llm_cfg.get("cache_file", "llm_cache.json")
        
        self.cache = self._load_cache()
        self.logger.info(f"DoubaoVerifier initialized. Model: {self.model_name}, Window: {self.window_sec}s")

    def _load_cache(self) -> Dict:
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save_cache(self):
        try:
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.warning(f"Failed to save LLM cache: {e}")

    def verify_timeline(self, visual_sec: OrderedDict, audio_sec: OrderedDict, text_sec: OrderedDict, duration: float) -> Dict[float, Dict]:
        """
        Verify the entire timeline in chunks using parallel LLM calls.
        Returns a dictionary mapping timestamp (sec) to LLM adjustments.
        """
        if not self.enabled or duration <= 0:
            return {}

        self.logger.info("Starting LLM verification...")
        adjustments = {}
        chunks = self._create_chunks(visual_sec, audio_sec, text_sec, duration)
        
        with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
            future_to_chunk = {
                executor.submit(self._process_chunk, chunk): chunk 
                for chunk in chunks
            }
            
            for future in as_completed(future_to_chunk):
                chunk_data = future_to_chunk[future]
                try:
                    result = future.result()
                    if result:
                        self._merge_adjustments(adjustments, result, chunk_data["start"], chunk_data["end"])
                        self.logger.info(f"LLM verified chunk {chunk_data['start']}-{chunk_data['end']}s: {result.get('emotion')} ({result.get('confidence')})")
                except Exception as e:
                    self.logger.error(f"Error processing chunk {chunk_data['start']}-{chunk_data['end']}: {e}")

        self._save_cache()
        return adjustments

    def _create_chunks(self, visual: OrderedDict, audio: OrderedDict, text: OrderedDict, duration: float) -> List[Dict]:
        chunks = []
        n_sec = int(np.ceil(duration))
        for start in range(0, n_sec, self.window_sec):
            end = min(start + self.window_sec, n_sec)
            
            # Aggregate data for this window
            v_summary = self._summarize_visual(visual, start, end)
            a_summary = self._summarize_audio(audio, start, end)
            t_content = self._summarize_text(text, start, end)
            
            chunks.append({
                "start": start,
                "end": end,
                "visual": v_summary,
                "audio": a_summary,
                "text": t_content
            })
        return chunks

    def _summarize_visual(self, data, start, end) -> str:
        emotions = []
        for i in range(start, end):
            if float(i) in data:
                emotions.append(data[float(i)].get("emotion", "neutral"))
        if not emotions:
            return "neutral"
        # Return top 2 most frequent
        counts = {}
        for e in emotions:
            counts[e] = counts.get(e, 0) + 1
        sorted_e = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        return ", ".join([f"{k} ({v})" for k, v in sorted_e[:2]])

    def _summarize_audio(self, data, start, end) -> str:
        intensities = []
        pitches = []
        for i in range(start, end):
            if float(i) in data:
                intensities.append(data[float(i)].get("intensity", 0))
                pitches.append(data[float(i)].get("pitch", 0))
        if not intensities:
            return "Low energy"
        avg_int = sum(intensities) / len(intensities)
        avg_pit = sum(pitches) / len(pitches)
        return f"Intensity: {avg_int:.2f}, Pitch: {avg_pit:.2f}"

    def _summarize_text(self, data, start, end) -> str:
        texts = []
        for i in range(start, end):
            if float(i) in data:
                content = data[float(i)].get("content", "").strip()
                if content:
                    texts.append(content)
        return " ".join(texts)

    def _process_chunk(self, chunk: Dict) -> Optional[Dict]:
        """Call LLM or retrieve from cache."""
        cache_key = self._generate_key(chunk)
        if cache_key in self.cache:
            return self.cache[cache_key]

        prompt = self._construct_prompt(chunk)
        response = self._call_doubao_api(prompt)
        
        if response:
            self.cache[cache_key] = response
            return response
        return None

    def _generate_key(self, chunk: Dict) -> str:
        raw = f"{chunk['visual']}|{chunk['audio']}|{chunk['text']}|{self.model_name}"
        return hashlib.md5(raw.encode()).hexdigest()

    def _construct_prompt(self, chunk: Dict) -> str:
        return f"""
        You are an expert multimodal emotion analyst specializing in both English and Chinese content. Analyze the following video segment ({chunk['start']}s - {chunk['end']}s):

        - Visual Cues: {chunk['visual']}
        - Audio Features: {chunk['audio']}
        - Speech Content (Chinese or English): "{chunk['text']}"

        Task:
        1. Analyze ALL available cues (visual, audio, speech) to determine the dominant emotion.
        2. IMPORTANT: Only label "neutral" when there is genuinely low emotional intensity across all modalities. When speakers express joy, anger, sadness, excitement, surprise, fear, or disgust, you MUST reflect that - do NOT default to "neutral" as a safe answer.
        3. Use one of these emotion labels: joy, anger, sadness, neutral, surprise, fear, disgust. For Chinese content (e.g., laughter, excited shouting, crying, angry shouting, fearful voice), map to the closest label above.
        4. Estimate Valence (-1.0 = very negative/distressed, 0.0 = neutral, 1.0 = very positive/joyful) and Arousal (0.0 = calm/still, 1.0 = highly excited/aroused).
        5. Provide a confidence score (0.0 to 1.0) indicating how certain you are about the emotion classification.

        Return ONLY a JSON object (no explanation, no markdown, pure JSON):
        {{
            "emotion": "string",
            "valence": float,
            "arousal": float,
            "confidence": float,
            "reasoning": "string"
        }}
        """

    def _call_doubao_api(self, prompt: str) -> Optional[Dict]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant designed to output JSON."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.3
        }
        
        retries = 3
        for i in range(retries):
            try:
                response = requests.post(
                    f"{self.api_base}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=60
                )
                response.raise_for_status()
                res_json = response.json()
                content = res_json["choices"][0]["message"]["content"]
                
                # Parse JSON from content (handle potential markdown blocks)
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0]
                elif "```" in content:
                    content = content.split("```")[1].split("```")[0]
                
                return json.loads(content.strip())
            except Exception as e:
                self.logger.warning(f"LLM request failed (attempt {i+1}/{retries}): {e}")
                time.sleep(1)
        
        return None

    def _merge_adjustments(self, adjustments: Dict, result: Dict, start: int, end: int):
        """Propagate LLM result to all seconds in the chunk."""
        for i in range(start, end):
            adjustments[float(i)] = result


class FusionEngine:
    """
    Fusion Engine: Combines Visual, Audio, and Text modalities into a continuous emotional stream.
    
    Features:
    1. Input Mapping: Converts modality-specific features to Valence/Arousal space.
    2. Adaptive Weighting: Dynamically adjusts weights based on confidence/occlusion.
    3. Temporal Smoothing: Uses sliding window to prevent jitter.
    4. Output: Generates standardized JSON and broadcasts via OSC.
    """

    # Emotion Centroids in Valence-Arousal Space (Approximate Russell's Circumplex)
    EMOTION_CENTROIDS = {
        "joy": (0.8, 0.6),
        "surprise": (0.3, 0.8),
        "anger": (-0.6, 0.7),
        "fear": (-0.5, 0.8),
        "disgust": (-0.6, 0.4),
        "sadness": (-0.7, -0.4),
        "neutral": (0.0, 0.0),
    }

    # Sarcasm/Irony keywords (Simple list for demonstration)
    SARCASM_KEYWORDS = ["yeah right", "sure", "great job", "thanks a lot", "whatever", "perfect"]

    def __init__(self, cfg: dict, logger):
        """Initialize fusion engine with config and logger."""
        self.cfg = cfg
        self.logger = logger
        
        # Configuration
        fusion_cfg = cfg.get("fusion", {})
        self.base_weights = np.array(fusion_cfg.get("base_weights", [0.4, 0.3, 0.3]), dtype=np.float32)
        self.smoothing_window_size = int(fusion_cfg.get("smoothing_window", 3))  # Seconds

        self.strong_text_boost = float(fusion_cfg.get("strong_text_boost", 0.2))
        self.high_energy_boost = float(fusion_cfg.get("high_energy_boost", 0.15))
        self.occlusion_penalty = float(fusion_cfg.get("occlusion_penalty", 0.25))
        self.high_energy_threshold = float(fusion_cfg.get("high_energy_threshold", 0.75))
        
        # OSC Configuration
        self.osc_enabled = OSC_AVAILABLE
        if self.osc_enabled:
            self.osc_ip = fusion_cfg.get("osc_ip", "127.0.0.1")
            self.osc_port = int(fusion_cfg.get("osc_port", 5005))
            self.osc_client = udp_client.SimpleUDPClient(self.osc_ip, self.osc_port)
            self.logger.info(f"OSC Client initialized at {self.osc_ip}:{self.osc_port}")
        else:
            self.logger.warning("python-osc not found, OSC broadcasting disabled.")

        # Mapping for 7 discrete visual emotions to V/A
        self.visual_va_map = {
            "happy": (0.8, 0.6),
            "surprise": (0.3, 0.8),
            "angry": (-0.6, 0.7),
            "fear": (-0.5, 0.8),
            "disgust": (-0.6, 0.4),
            "sad": (-0.7, -0.4),
            "neutral": (0.0, 0.0),
        }
        
        # Initialize Doubao Verifier
        self.verifier = DoubaoVerifier(cfg, logger)

    def fuse(
        self,
        visual_sec: OrderedDict,
        audio_sec: OrderedDict,
        text_sec: OrderedDict,
        duration_sec: Optional[float] = None,
        perf: Optional[Dict] = None,
    ) -> OrderedDict:
        """
        Main fusion process.
        
        Args:
            visual_sec: Dictionary of visual results per second.
            audio_sec: Dictionary of audio results per second.
            text_sec: Dictionary of text results per second.
            duration_sec: Total duration of the content.
            perf: Performance metrics.
            
        Returns:
            OrderedDict containing the fused emotional timeline.
        """
        # Determine duration
        if not duration_sec or duration_sec <= 0:
            duration_sec = max(
                float(visual_sec.get("_meta", {}).get("duration_sec", 0.0)),
                float(audio_sec.get("_meta", {}).get("duration_sec", 0.0)),
                float(text_sec.get("_meta", {}).get("duration_sec", 0.0)),
            )
            
        n_sec = int(np.ceil(duration_sec)) if duration_sec > 0 else 0
        self.logger.info(f"Starting fusion for {n_sec} seconds...")

        # --- LLM Verification Step ---
        llm_adjustments = self.verifier.verify_timeline(visual_sec, audio_sec, text_sec, duration_sec)
        # -----------------------------

        raw_fusion_series = []
        final_output = OrderedDict()
        
        # 1. Per-second Fusion Calculation
        for sec in range(n_sec):
            ts = float(sec)
            
            # Get modality data for this second
            v_data = visual_sec.get(ts, self._default_visual())
            a_data = audio_sec.get(ts, self._default_audio())
            t_data = text_sec.get(ts, self._default_text())
            
            # --- Input Mapping ---
            
            # Visual: Map discrete emotion probs to V/A (Weighted average of centroids)
            v_valence, v_arousal = self._map_visual_to_va(v_data)
            
            # Audio: Map Intensity/Pitch to Arousal (Valence is usually hard from audio alone, keep 0 or weak)
            a_valence, a_arousal = self._map_audio_to_va(a_data)
            
            # Text: Map sentiment to V/A and apply Sarcasm Correction
            t_valence, t_arousal = self._map_text_to_va(t_data)
            
            # --- Adaptive Weighting ---
            weights = self._calculate_adaptive_weights(v_data, a_data, t_data)
            
            # --- Weighted Fusion ---
            fused_valence = float(
                weights[0] * v_valence +
                weights[1] * a_valence +
                weights[2] * t_valence
            )
            fused_arousal = float(
                weights[0] * v_arousal +
                weights[1] * a_arousal +
                weights[2] * t_arousal
            )
            
            # --- LLM Refinement ---
            llm_info = {}
            if ts in llm_adjustments:
                adj = llm_adjustments[ts]
                llm_v = float(adj.get("valence", 0.0))
                llm_a = float(adj.get("arousal", 0.0))
                conf = float(adj.get("confidence", 0.5))
                
                # Check for large discrepancies
                diff = np.sqrt((fused_valence - llm_v)**2 + (fused_arousal - llm_a)**2)
                if diff > 0.5:
                    self.logger.warning(f"Large emotion discrepancy at {ts}s: Local=({fused_valence:.2f},{fused_arousal:.2f}) vs LLM=({llm_v:.2f},{llm_a:.2f})")
                
                # Smart Fusion: Weighted blend based on confidence
                # If confidence is high, pull result towards LLM
                alpha = min(0.6, conf * 0.6)  # Max influence 60%
                fused_valence = (1 - alpha) * fused_valence + alpha * llm_v
                fused_arousal = (1 - alpha) * fused_arousal + alpha * llm_a
                
                llm_info = {
                    "suggested_va": [llm_v, llm_a],
                    "confidence": conf,
                    "reasoning": adj.get("reasoning", "")
                }
            # ----------------------
            
            raw_fusion_series.append({
                "timestamp": ts,
                "valence": fused_valence,
                "arousal": fused_arousal,
                "weights": [float(w) for w in weights],
                "modality_va": {
                    "visual": [float(v_valence), float(v_arousal)],
                    "audio": [float(a_valence), float(a_arousal)],
                    "text": [float(t_valence), float(t_arousal)]
                },
                "text_content": str(t_data.get("content", "")),
                "llm_verification": llm_info
            })

        # 2. Temporal Smoothing (Sliding Window)
        smoothed_series = self._smooth_series(raw_fusion_series)
        
        # 3. Final Output Generation & Broadcasting
        results_list = []
        for item in smoothed_series:
            ts = item["timestamp"]
            valence = item["valence"]
            arousal = item["arousal"]
            
            # Determine Primary Emotion from V/A
            primary_emotion = self._get_primary_emotion(valence, arousal)
            
            # Construct Final Object
            result_obj = {
                "timestamp": ts,
                "valence": round(valence, 4),
                "arousal": round(arousal, 4),
                "primary_emotion": primary_emotion,
                "text": item.get("text_content", ""),
                "details": item["modality_va"], # Include debug info
                "fusion_weights": [round(w, 2) for w in item["weights"]]
            }
            
            final_output[ts] = result_obj
            results_list.append(result_obj)
            
            # Broadcast via OSC
            self._broadcast_osc(result_obj)

        # 4. Save to JSON
        try:
            with open("final_emotions.json", "w", encoding="utf-8") as f:
                json.dump(results_list, f, indent=2, ensure_ascii=False)
            self.logger.info("Fused emotions saved to final_emotions.json")
        except Exception as e:
            self.logger.error(f"Failed to save final_emotions.json: {e}")

        final_output["_meta"] = {
            "duration_sec": duration_sec,
            "perf": perf or {}
        }
        
        return final_output

    def _map_visual_to_va(self, v_data: Dict) -> Tuple[float, float]:
        """Map visual 7-class probs to V/A."""
        probs = np.array(v_data.get("probs", [1.0/7.0]*7), dtype=np.float32)
        # Normalize just in case
        if probs.sum() > 0:
            probs /= probs.sum()
            
        # Weighted sum of emotion centroids
        # Assuming probs order: ["happy", "angry", "sad", "surprise", "fear", "disgust", "neutral"]
        # This order must match VisualAnalyzer.EMOTIONS
        emotions_order = ["happy", "angry", "sad", "surprise", "fear", "disgust", "neutral"]
        
        val_sum = 0.0
        aro_sum = 0.0
        
        for i, emotion in enumerate(emotions_order):
            prob = probs[i]
            centroid = self.visual_va_map.get(emotion, (0.0, 0.0))
            val_sum += prob * centroid[0]
            aro_sum += prob * centroid[1]
            
        return val_sum, aro_sum

    def _map_audio_to_va(self, a_data: Dict) -> Tuple[float, float]:
        """Map audio features to V/A (Primary mapping to Arousal)."""
        intensity = float(a_data.get("intensity", 0.0))
        pitch = float(a_data.get("pitch", 0.0))
        
        # Normalize pitch (rough estimation, 50Hz to 400Hz range)
        pitch_norm = np.clip((pitch - 50.0) / (350.0), 0.0, 1.0)
        
        # Arousal is a mix of intensity (loudness) and pitch (excitement)
        arousal = 0.6 * intensity + 0.4 * pitch_norm
        
        # Audio Valence is hard; usually approximated by pitch variance or spectral features.
        # Here we keep it neutral or slightly influenced by pitch (higher pitch sometimes = happier/scared)
        # For safety, let's keep valence close to 0 unless we have better features.
        valence = 0.0 
        
        return valence, arousal

    def _map_text_to_va(self, t_data: Dict) -> Tuple[float, float]:
        """Map text sentiment to V/A with Sarcasm Correction."""
        valence = float(t_data.get("valence", 0.0))
        arousal = float(t_data.get("arousal", 0.0))
        content = str(t_data.get("content", "")).lower()
        
        # Sarcasm Detection
        is_sarcastic = any(kw in content for kw in self.SARCASM_KEYWORDS)
        
        if is_sarcastic:
            # Flip valence (e.g. positive words used negatively)
            valence = -valence
            # Maybe increase arousal due to sarcastic tone?
            arousal = min(1.0, arousal + 0.2)
            
        return valence, arousal

    def _calculate_adaptive_weights(self, v_data: Dict, a_data: Dict, t_data: Dict) -> np.ndarray:
        return self._dynamic_weights(v_data, a_data, t_data)

    def _normalize_weights(self, weights: np.ndarray) -> np.ndarray:
        w = np.array(weights, dtype=np.float32, copy=True)
        w = np.maximum(w, 0.0)
        s = float(w.sum())
        if s <= 0:
            return np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)
        return w / s

    def _dynamic_weights(self, visual: Dict, audio: Dict, text: Dict) -> np.ndarray:
        w = self.base_weights.copy()

        if bool(visual.get("face_occluded", False)):
            penalty = max(0.0, float(self.occlusion_penalty))
            v_take = min(float(w[0]), penalty)
            w[0] = float(w[0]) - v_take
            w[1] = float(w[1]) + v_take * 0.6
            w[2] = float(w[2]) + v_take * 0.4

        if bool(text.get("has_strong_emotion_words", False)):
            boost = max(0.0, float(self.strong_text_boost))
            w[2] = float(w[2]) + boost

        try:
            intensity = float(audio.get("intensity", 0.0))
        except Exception:
            intensity = 0.0
        if intensity >= float(self.high_energy_threshold):
            boost = max(0.0, float(self.high_energy_boost))
            w[1] = float(w[1]) + boost

        return self._normalize_weights(w)

    def _smooth_series(self, series: List[Dict]) -> List[Dict]:
        """Apply sliding window smoothing to Valence/Arousal."""
        if not series:
            return []
            
        window = self.smoothing_window_size
        smoothed = []
        
        # Extract V and A arrays
        valences = [item["valence"] for item in series]
        arousals = [item["arousal"] for item in series]
        
        # Simple moving average
        for i in range(len(series)):
            start_idx = max(0, i - window + 1)
            end_idx = i + 1
            
            v_mean = sum(valences[start_idx:end_idx]) / (end_idx - start_idx)
            a_mean = sum(arousals[start_idx:end_idx]) / (end_idx - start_idx)
            
            # Create new item with smoothed values
            item = series[i].copy()
            item["valence"] = v_mean
            item["arousal"] = a_mean
            smoothed.append(item)
            
        return smoothed

    def _get_primary_emotion(self, valence: float, arousal: float) -> str:
        """Find closest discrete emotion centroid."""
        min_dist = float("inf")
        best_emotion = "neutral"
        
        for emotion, (c_v, c_a) in self.EMOTION_CENTROIDS.items():
            dist = (valence - c_v)**2 + (arousal - c_a)**2
            if dist < min_dist:
                min_dist = dist
                best_emotion = emotion
                
        return best_emotion

    def _broadcast_osc(self, result: Dict):
        """Send result via OSC."""
        if not self.osc_enabled:
            return
            
        try:
            # Address: /emotion
            # Args: valence, arousal, primary_emotion
            self.osc_client.send_message("/emotion", [
                float(result["valence"]),
                float(result["arousal"]),
                str(result["primary_emotion"])
            ])
        except Exception as e:
            # Don't spam logs
            pass

    def _default_visual(self) -> Dict:
        return {"probs": [1.0/7.0]*7, "face_occluded": True}

    def _default_audio(self) -> Dict:
        return {"intensity": 0.0, "pitch": 0.0}

    def _default_text(self) -> Dict:
        return {"valence": 0.0, "arousal": 0.0, "content": ""}
