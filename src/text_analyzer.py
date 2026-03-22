import os
import re
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np


class TextAnalyzer:
    """Analyze text content from video (ASR) or subtitles."""

    def __init__(self, cfg: dict, logger):
        """Initialize text analyzer."""
        self.cfg = cfg
        self.logger = logger
        
        text_cfg = cfg.get("text", {})
        self.use_whisper = text_cfg.get("source", {}).get("use_whisper", False)
        self.srt_path = text_cfg.get("source", {}).get("srt_path", None)
        self.bert_model_name = text_cfg.get("bert", {}).get("model_name", "bert-base-uncased")
        
        self.logger.info("初始化 TextAnalyzer (Use Whisper: %s, SRT: %s)", self.use_whisper, self.srt_path)
        
        self._tokenizer = None
        self._model = None
        self._whisper_model = None

    def analyze(self, video_path: str, duration_sec: Optional[float]) -> OrderedDict:
        """Extract text and analyze sentiment per second."""
        self.logger.info("开始文本分析 / Starting text analysis...")
        
        # 1. Get text segments (start, end, text)
        segments = self._get_text_segments(video_path)
        
        if not segments:
            self.logger.warning("未找到文本段落，将使用空文本结果 / No text segments found, using empty results.")
        
        # 2. Analyze sentiment for each segment
        analyzed_segments = []
        for start, end, text in segments:
            sentiment, valence, arousal, strong = self._analyze_segment_sentiment(text)
            analyzed_segments.append({
                "start": start,
                "end": end,
                "content": text,
                "sentiment": sentiment,
                "valence": valence,
                "arousal": arousal,
                "has_strong_emotion_words": strong
            })
            
        # 3. Align to seconds
        if duration_sec is None or duration_sec <= 0:
            if analyzed_segments:
                duration_sec = max(s["end"] for s in analyzed_segments)
            else:
                duration_sec = 0.0
                
        per_second = self._align_to_seconds(analyzed_segments, duration_sec)
        per_second["_meta"] = {"duration_sec": float(duration_sec)}
        
        self.logger.info("文本分析完成 / Text analysis complete.")
        return per_second

    def _get_text_segments(self, video_path: str) -> List[Tuple[float, float, str]]:
        """Retrieve text segments from SRT or Whisper."""
        segments = []
        
        # Try SRT first
        if self.srt_path and os.path.exists(self.srt_path):
            try:
                segments = self._parse_srt(self.srt_path)
                self.logger.info("已加载字幕文件 / Loaded subtitles: %s", self.srt_path)
                return segments
            except Exception as e:
                self.logger.error("解析 SRT 失败 / Failed to parse SRT: %s", e)
        
        # Try Whisper
        if self.use_whisper:
            try:
                segments = self._run_whisper(video_path)
                return segments
            except Exception as e:
                self.logger.error("Whisper 识别失败 / Whisper failed: %s", e)
                
        return segments

    def _parse_srt(self, path: str) -> List[Tuple[float, float, str]]:
        """Simple SRT parser."""
        segments = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
            
        blocks = re.split(r'\n\s*\n', content.strip())
        for block in blocks:
            lines = block.split('\n')
            if len(lines) >= 3:
                # Time line: 00:00:01,000 --> 00:00:04,000
                time_line = lines[1]
                text = " ".join(lines[2:])
                
                m = re.match(r'(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)', time_line)
                if m:
                    parts = [int(x) for x in m.groups()]
                    start = parts[0]*3600 + parts[1]*60 + parts[2] + parts[3]/1000.0
                    end = parts[4]*3600 + parts[5]*60 + parts[6] + parts[7]/1000.0
                    segments.append((start, end, text))
                    
        return segments

    def _ensure_ffmpeg_available(self):
        """Ensure ffmpeg is in PATH for Whisper."""
        import shutil
        if shutil.which("ffmpeg"):
            return

        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            # Whisper expects 'ffmpeg' command. imageio provides a full path to an exe with versioned name.
            # We need to make 'ffmpeg' command available in PATH.
            
            # Use a 'bin' directory in the project root
            target_dir = os.path.abspath(os.path.join(os.getcwd(), "bin"))
            if not os.path.exists(target_dir):
                os.makedirs(target_dir, exist_ok=True)
            
            target_ffmpeg = os.path.join(target_dir, "ffmpeg.exe")
            
            if not os.path.exists(target_ffmpeg):
                self.logger.info(f"配置 Whisper 所需的 ffmpeg / Setting up ffmpeg for Whisper from {ffmpeg_exe}...")
                shutil.copy(ffmpeg_exe, target_ffmpeg)
            
            # Add bin dir to PATH
            if target_dir not in os.environ["PATH"]:
                os.environ["PATH"] = target_dir + os.pathsep + os.environ["PATH"]
                self.logger.info(f"已添加 ffmpeg 到 PATH / Added ffmpeg to PATH: {target_dir}")

        except Exception as e:
            self.logger.warning(f"无法自动配置 ffmpeg / Could not setup ffmpeg automatically: {e}")

    def _run_whisper(self, video_path: str) -> List[Tuple[float, float, str]]:
        """Run Whisper ASR."""
        self._ensure_ffmpeg_available()
        try:
            import whisper
        except ImportError:
            self.logger.error("未找到 openai-whisper 库 / openai-whisper not found. Please install it.")
            return []

        model_size = self.cfg.get("text", {}).get("whisper_model", "small")
        self.logger.info(f"正在加载 Whisper 模型 ({model_size}) ... / Loading Whisper model ({model_size})...")
        
        # Determine device
        device = "cuda" if np.any([os.environ.get("CUDA_VISIBLE_DEVICES"), True]) else "cpu"
        try:
            import torch
            if not torch.cuda.is_available():
                device = "cpu"
        except ImportError:
            device = "cpu"
            
        self.logger.info(f"Whisper device: {device}")

        if self._whisper_model is None:
            self._whisper_model = whisper.load_model(model_size, device=device)

        self.logger.info("正在进行语音识别... / Transcribing audio...")
        
        # Whisper can handle video files directly via ffmpeg
        # Note: fp16=False if on CPU to avoid warnings
        fp16 = (device == "cuda")
        result = self._whisper_model.transcribe(video_path, fp16=fp16)
        
        segments = []
        for seg in result.get("segments", []):
            start = float(seg["start"])
            end = float(seg["end"])
            text = seg["text"].strip()
            segments.append((start, end, text))
            
        self.logger.info(f"识别完成，共 {len(segments)} 个片段 / Transcription complete, {len(segments)} segments.")
        return segments

    def _analyze_segment_sentiment(self, text: str) -> Tuple[List[float], float, float, bool]:
        """
        Analyze sentiment of a text segment.
        Returns: (probs, valence, arousal, is_strong)
        probs: [negative, neutral, positive] (approx)
        """
        # Placeholder logic: simple keyword matching or dummy values
        # In a real scenario, we would load BERT here.
        
        # Using a very simple lexicon-based heuristic for demo purposes
        # to ensure it runs without heavy ML deps for now.
        
        text_lower = text.lower()
        # English lexicon
        pos_words = {"good", "great", "happy", "excellent", "love", "wonderful", "best", "like"}
        neg_words = {"bad", "terrible", "sad", "awful", "hate", "worst", "fail", "wrong"}
        strong_words = {"amazing", "furious", "terrified", "ecstatic", "devastated"}
        
        # Chinese lexicon (Basic)
        cn_pos = {"好", "棒", "强", "美", "爱", "喜", "赢", "胜", "乐", "笑", "优", "赞", "富", "发财", "爽"}
        cn_neg = {"坏", "差", "糟", "悲", "哀", "痛", "苦", "恨", "死", "鬼", "穷", "输", "败", "烦", "怒", "榨", "滚", "杀", "没油水", "亏"}
        cn_strong = {"死", "杀", "绝", "爆", "极", "最", "恨", "怒", "爱", "狂"}
        
        score = 0.0
        strong = False
        
        # English matching
        words = re.findall(r'\w+', text_lower)
        for w in words:
            if w in pos_words:
                score += 1.0
            elif w in neg_words:
                score -= 1.0
            if w in strong_words:
                strong = True
                if w in pos_words or "amaz" in w:
                    score += 2.0
                else:
                    score -= 2.0

        # Chinese matching (character or substring based)
        for w in cn_pos:
            if w in text:
                score += 1.0
        for w in cn_neg:
            if w in text:
                score -= 1.0
        for w in cn_strong:
            if w in text:
                strong = True
                if w in cn_pos: # Overlap check
                    score += 1.0
                elif w in cn_neg:
                    score -= 1.0

        # Normalize score to valence [-1, 1]
        # For Chinese, text length is shorter, so we adjust denominator
        denom = len(words) * 0.5 + 1.0
        if len(words) == 0 and len(text) > 0:
             # Likely Chinese only
             denom = len(text) * 0.3 + 1.0
        
        valence = np.clip(score / denom, -1.0, 1.0)
            
        # Arousal: loosely based on "strong" words or exclamation marks
        arousal = 0.0
        if strong or "!" in text:
            arousal = 0.6 + 0.4 * abs(valence)
        else:
            arousal = 0.2 + 0.3 * abs(valence)
            
        # Map valence to probabilities [neg, neu, pos]
        # v = -1 -> [1, 0, 0]
        # v = 0  -> [0, 1, 0]
        # v = 1  -> [0, 0, 1]
        
        probs = [0.0, 0.0, 0.0]
        if valence < -0.3:
            probs[0] = min(1.0, -valence)
            probs[1] = 1.0 - probs[0]
        elif valence > 0.3:
            probs[2] = min(1.0, valence)
            probs[1] = 1.0 - probs[2]
        else:
            probs[1] = 1.0
            
        return probs, float(valence), float(arousal), strong

    def _align_to_seconds(self, segments: List[Dict], duration_sec: float) -> OrderedDict:
        """Align text segments to a per-second grid."""
        out = OrderedDict()
        n_sec = int(np.ceil(duration_sec))
        
        # Pre-sort segments
        segments.sort(key=lambda x: x["start"])
        
        for sec in range(n_sec):
            t0 = float(sec)
            t1 = float(sec + 1)
            
            # Find segments overlapping with this second
            active = []
            for seg in segments:
                if seg["end"] > t0 and seg["start"] < t1:
                    active.append(seg)
            
            if not active:
                out[t0] = {
                    "content": "",
                    "sentiment": [0.0, 1.0, 0.0],
                    "valence": 0.0,
                    "arousal": 0.0,
                    "has_strong_emotion_words": False
                }
            else:
                # Merge active segments
                # For simplicity, take the one with largest overlap or just the first
                # Or combine text
                
                texts = [s["content"] for s in active]
                combined_text = " ".join(texts)
                
                # Average metrics
                avg_valence = float(np.mean([s["valence"] for s in active]))
                avg_arousal = float(np.mean([s["arousal"] for s in active]))
                any_strong = any(s["has_strong_emotion_words"] for s in active)
                
                # Average probs
                avg_probs = np.mean([s["sentiment"] for s in active], axis=0).tolist()
                
                out[t0] = {
                    "content": combined_text,
                    "sentiment": avg_probs,
                    "valence": avg_valence,
                    "arousal": avg_arousal,
                    "has_strong_emotion_words": any_strong
                }
                
        return out
