import argparse
import json
import logging
import os
import sys

# Load .env file if exists
try:
    from dotenv import load_dotenv
    # Try .env in project root
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path)
except ImportError:
    pass  # python-dotenv not installed, skip

# Suppress TensorFlow/oneDNN logs
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import time
import numpy as np
from collections import OrderedDict
from typing import Dict, List, Optional, Any, Tuple
import yaml

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.audio_processor import AudioProcessor
from src.text_analyzer import TextAnalyzer
from src.visual_analyzer import VisualAnalyzer
from src.fusion_engine import DoubaoVerifier


def get_project_root() -> str:
    """Get the project root directory."""
    # Get the directory containing this file (src/), then go up one level
    src_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(src_dir)


def setup_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("llm_analyzer")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    project_root = get_project_root()
    if not os.path.isabs(config_path):
        config_path = os.path.join(project_root, config_path)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def validate_config(cfg: dict, video_path: str = None) -> List[str]:
    """Validate configuration and return list of warnings."""
    warnings = []

    # Check LLM configuration
    llm_cfg = cfg.get("fusion", {}).get("llm", {})
    if llm_cfg.get("enabled", False):
        api_key = os.environ.get("DOUBAO_API_KEY", llm_cfg.get("api_key", ""))
        if not api_key:
            warnings.append("LLM is enabled but no API key found (set DOUBAO_API_KEY env var)")

    # Check video path if provided
    if video_path and not os.path.exists(video_path):
        warnings.append(f"Video file not found: {video_path}")

    # Check fusion weights
    base_weights = cfg.get("fusion", {}).get("base_weights", [0.4, 0.3, 0.3])
    if len(base_weights) != 3 or abs(sum(base_weights) - 1.0) > 0.01:
        warnings.append(f"Invalid fusion weights: {base_weights}, expected sum to 1.0")

    return warnings


def get_data_dir() -> str:
    """Get the data directory path."""
    return os.path.join(get_project_root(), "data")


def get_output_dir() -> str:
    """Get the output directory path."""
    return os.path.join(get_data_dir(), "output")


def get_cache_dir() -> str:
    """Get the cache directory path."""
    return os.path.join(get_data_dir(), "cache")


def get_video_name(video_path: str) -> str:
    """Get video name (without extension) as identifier."""
    return os.path.splitext(os.path.basename(video_path))[0]


def get_video_output_dir(video_path: str) -> str:
    """Get the output directory for a specific video."""
    video_name = get_video_name(video_path)
    return os.path.join(get_output_dir(), video_name)


def is_video_processed(video_path: str) -> bool:
    """Check if video has already been processed."""
    video_output_dir = get_video_output_dir(video_path)
    final_emotions_path = os.path.join(video_output_dir, "final_emotions.json")
    return os.path.exists(final_emotions_path)


def get_processed_videos() -> List[Dict[str, Any]]:
    """Get list of all processed videos."""
    output_dir = get_output_dir()
    videos = []

    if not os.path.exists(output_dir):
        return videos

    for item in os.listdir(output_dir):
        video_dir = os.path.join(output_dir, item)
        if not os.path.isdir(video_dir):
            continue

        final_path = os.path.join(video_dir, "final_emotions.json")
        if os.path.exists(final_path):
            # Get video file path from metadata if available
            meta_path = os.path.join(video_dir, "video_meta.json")
            video_file_path = ""
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                        video_file_path = meta.get("video_path", "")
                except Exception:
                    pass

            videos.append({
                "name": item,
                "display_name": item,
                "video_path": video_file_path
            })

    return videos


class LLMVideoAnalyzer:
    """
    Orchestrates the analysis pipeline:
    1. Extract visual, audio, text features.
    2. Use LLM (Doubao) to fuse and generate the final emotion timeline.
    3. Output JSON compatible with emotion_ui.html.
    """

    def __init__(self, video_path: str, config_path: str, output_dir: str = None):
        self.video_path = video_path
        self.config_path = config_path
        self.cfg = load_config(config_path)
        self.logger = setup_logging(self.cfg.get("logging", {}).get("level", "INFO"))

        # Use video-specific output directory if provided
        if output_dir:
            self.video_output_dir = output_dir
        else:
            self.video_output_dir = get_video_output_dir(video_path)

        # Validate configuration
        warnings = validate_config(self.cfg, video_path)
        for w in warnings:
            self.logger.warning(f"Config: {w}")

        # Update cache file path to data/cache/
        cache_dir = get_cache_dir()
        if "fusion" not in self.cfg:
            self.cfg["fusion"] = {}
        if "llm" not in self.cfg["fusion"]:
            self.cfg["fusion"]["llm"] = {}
        cache_file = self.cfg["fusion"]["llm"].get("cache_file", "llm_cache.json")
        if not os.path.isabs(cache_file):
            self.cfg["fusion"]["llm"]["cache_file"] = os.path.join(cache_dir, cache_file)

        # Ensure LLM is enabled in config for this script to work
        if not self.cfg.get("fusion", {}).get("llm", {}).get("enabled", False):
            self.logger.warning("LLM is disabled in config. Enabling it temporarily for this script.")
            self.cfg["fusion"]["llm"]["enabled"] = True

        self.visual_analyzer = VisualAnalyzer(self.cfg, self.logger)
        self.audio_processor = AudioProcessor(self.cfg, self.logger)
        self.text_analyzer = TextAnalyzer(self.cfg, self.logger)

        # We reuse DoubaoVerifier logic but interpret it as the primary source
        self.llm_engine = DoubaoVerifier(self.cfg, self.logger)

    def run(self):
        self.logger.info(f"Starting LLM-driven analysis for: {self.video_path}")

        t0 = time.perf_counter()

        # Get duration from audio processor
        self.logger.info("Extracting basic metadata...")
        duration = 0.0

        self.logger.info("Step 1/4: Visual Analysis (Facial Emotion Recognition)...")
        visual_sec = self.visual_analyzer.analyze(self.video_path)
        if visual_sec and "_meta" in visual_sec:
            duration = visual_sec["_meta"].get("duration_sec", duration)

        self.logger.info("Step 2/4: Audio Analysis (Basic features only)...")
        audio_sec = self.audio_processor.analyze(self.video_path, None)
        if audio_sec and "_meta" in audio_sec and duration <= 0:
            duration = audio_sec["_meta"].get("duration_sec", 0.0)

        self.logger.info("Step 3/4: Text Analysis (ASR/SRT)...")
        text_sec = self.text_analyzer.analyze(self.video_path, duration)

        # 2. LLM Fusion
        self.logger.info("Step 4/4: LLM Analysis (Doubao)...")
        llm_results = self.llm_engine.verify_timeline(visual_sec, audio_sec, text_sec, duration)

        # 3. Construct Final Timeline
        self.logger.info("Constructing final timeline...")
        final_timeline = self._construct_timeline(llm_results, duration, visual_sec, audio_sec, text_sec)

        # 4. Save Outputs
        self.logger.info("Saving results...")
        self._save_results(final_timeline, visual_sec, audio_sec, text_sec, duration)

        total_time = time.perf_counter() - t0
        self.logger.info(f"Analysis complete in {total_time:.2f}s")

    def _construct_timeline(self, llm_results: Dict[float, Dict], duration: float, visual_sec: OrderedDict, audio_sec: OrderedDict, text_sec: OrderedDict) -> List[Dict]:
        """Convert LLM results into the list format required by ui_server.py."""
        timeline = []
        n_sec = int(np.ceil(duration))

        for sec in range(n_sec):
            ts = float(sec)

            # Default values if LLM failed for this second
            valence = 0.0
            arousal = 0.0
            emotion = "neutral"
            reasoning = ""
            confidence = 0.0

            if ts in llm_results:
                res = llm_results[ts]
                valence = float(res.get("valence", 0.0))
                arousal = float(res.get("arousal", 0.0))
                emotion = str(res.get("emotion", "neutral"))
                reasoning = str(res.get("reasoning", ""))
                confidence = float(res.get("confidence", 0.0))

            # Get visual emotion if available
            visual_emotion = "neutral"
            visual_confidence = 0.0
            if ts in visual_sec:
                vis_data = visual_sec[ts]
                visual_emotion = vis_data.get("emotion", "neutral")
                visual_confidence = vis_data.get("confidence", 0.0)

            # Get text content if available
            text_content = ""
            if ts in text_sec:
                text_content = text_sec[ts].get("content", "")

            # Get audio intensity for context
            audio_intensity = 0.0
            if ts in audio_sec:
                audio_intensity = audio_sec[ts].get("intensity", 0.0)

            # Use fusion weights from config, default to balanced [0.3, 0.3, 0.4]
            fusion_weights = self.cfg.get("fusion", {}).get("base_weights", [0.3, 0.3, 0.4])

            # Construct item
            item = {
                "timestamp": ts,
                "valence": round(valence, 4),
                "arousal": round(arousal, 4),
                "primary_emotion": emotion,
                "text": text_content,
                "details": {
                    "reasoning": reasoning,
                    "confidence": confidence,
                    "source": "doubao-llm",
                    "visual_emotion": visual_emotion,
                    "visual_confidence": visual_confidence,
                    "audio_intensity": audio_intensity
                },
                "fusion_weights": fusion_weights
            }
            timeline.append(item)

        return timeline

    def _save_results(self, timeline: List[Dict], visual_sec: OrderedDict, audio_sec: OrderedDict, text_sec: OrderedDict, duration: float):
        """Save results to video-specific output directory."""
        os.makedirs(self.video_output_dir, exist_ok=True)

        # Save video metadata
        meta_path = os.path.join(self.video_output_dir, "video_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "video_path": self.video_path,
                "video_name": get_video_name(self.video_path),
                "processed_at": time.strftime("%Y-%m-%d %H:%M:%S")
            }, f, indent=2, ensure_ascii=False)

        # Save final_emotions.json (Used by UI)
        final_emotions_path = os.path.join(self.video_output_dir, "final_emotions.json")
        with open(final_emotions_path, "w", encoding="utf-8") as f:
            json.dump(timeline, f, indent=2, ensure_ascii=False)

        # Save multimodal.json (Used by UI for meta info)
        multimodal_data = OrderedDict()
        multimodal_data["_meta"] = {
            "duration_sec": duration,
            "fps": visual_sec.get("_meta", {}).get("fps", 25.0)
        }
        multimodal_path = os.path.join(self.video_output_dir, "multimodal.json")
        with open(multimodal_path, "w", encoding="utf-8") as f:
            json.dump(multimodal_data, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Saved results to {self.video_output_dir}")


def find_video(video_path: str = None) -> Optional[str]:
    """Find video file in data/videos/ directory."""
    videos_dir = os.path.join(get_data_dir(), "videos")
    if not os.path.exists(videos_dir):
        videos_dir = get_project_root()

    if video_path and os.path.exists(video_path):
        return video_path

    # Search for video files
    candidates = []
    for ext in [".mp4", ".mov", ".mkv", ".webm"]:
        for root, dirs, files in os.walk(get_project_root()):
            for f in files:
                if f.lower().endswith(ext):
                    candidates.append(os.path.join(root, f))

    if candidates:
        candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return candidates[0]

    return None


def main():
    parser = argparse.ArgumentParser(description="LLM-driven Video Emotion Analysis")
    parser.add_argument("--video", type=str, default=None, help="Path to video file")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--skip-analysis", action="store_true", help="Skip analysis")
    parser.add_argument("--force", action="store_true", help="Force re-analysis even if already processed")

    args = parser.parse_args()

    # Resolve video path
    video_path = args.video
    if not video_path:
        video_path = find_video()
        if video_path:
            print(f"Auto-detected video: {video_path}")
        else:
            print("Error: No video found. Please specify --video")
            sys.exit(1)

    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)

    # Check if already processed
    if not args.force and is_video_processed(video_path):
        video_name = get_video_name(video_path)
        video_output_dir = get_video_output_dir(video_path)
        print(f"Video '{video_name}' has already been processed.")
        print(f"Results available at: {video_output_dir}")
        print("Use --force to re-analyze")
        return

    if not args.skip_analysis:
        try:
            analyzer = LLMVideoAnalyzer(video_path, args.config)
            analyzer.run()
        except Exception as e:
            print(f"Analysis failed: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    print(f"Analysis complete. Results saved to {get_video_output_dir(video_path)}")


if __name__ == "__main__":
    main()
