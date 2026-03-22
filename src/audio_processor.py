import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import torch


@dataclass
class AudioChunk:
    """Container for a time-stamped audio chunk."""

    start_sec: float
    end_sec: float
    samples: np.ndarray


class AudioProcessor:
    """Extract audio features and Wav2Vec2 embeddings aligned per second."""

    def __init__(self, cfg: dict, logger):
        """Initialize audio processor and lazy-load models."""
        self.cfg = cfg
        self.logger = logger
        self.device = self._resolve_device(cfg.get("system", {}).get("device", "auto"))
        self.sr = int(cfg.get("audio", {}).get("processing", {}).get("sample_rate", 16000))
        self.chunk_sec = float(cfg.get("audio", {}).get("processing", {}).get("chunk_sec", 1.0))
        self.overlap_ms = float(cfg.get("audio", {}).get("processing", {}).get("overlap_ms", 50.0))
        self.use_wav2vec = cfg.get("audio", {}).get("wav2vec2", {}).get("enabled", False)
        self.model_name = cfg.get("audio", {}).get("wav2vec2", {}).get("model_name", "facebook/wav2vec2-base-960h")
        self.batch_size = int(cfg.get("audio", {}).get("wav2vec2", {}).get("batch_size", 8))
        self._processor = None
        self._model = None

    def analyze(self, video_path: str, duration_sec: Optional[float]) -> OrderedDict:
        """Analyze audio and return per-second features with optional interpolation."""
        wav_path = None
        try:
            wav_path = self._ensure_wav(video_path)
            y, sr = librosa.load(wav_path, sr=self.sr, mono=True)
        finally:
            # Always clean up temporary WAV file
            if wav_path is not None and wav_path != video_path:
                try:
                    if os.path.exists(wav_path):
                        os.remove(wav_path)
                except Exception:
                    pass  # Ignore cleanup errors

        if duration_sec is None or duration_sec <= 0:
            duration_sec = float(len(y) / sr)

        chunks = self._chunk_audio(y, sr)
        if not chunks:
            per_second: OrderedDict = OrderedDict()
            per_second["_meta"] = {"duration_sec": float(duration_sec)}
            return per_second

        raw_rms = np.array([self._rms(c.samples) for c in chunks], dtype=np.float32)
        rms_norm = self._minmax(raw_rms)

        embeddings, pitches = self._extract_embeddings_and_pitch(chunks, sr)
        per_chunk = []
        for idx, c in enumerate(chunks):
            per_chunk.append(
                {
                    "start_sec": float(c.start_sec),
                    "end_sec": float(c.end_sec),
                    "embedding": embeddings[idx],
                    "intensity": float(rms_norm[idx]),
                    "pitch": float(pitches[idx]),
                }
            )

        per_second = self._align_to_seconds(per_chunk, duration_sec)
        per_second["_meta"] = {
            "duration_sec": float(duration_sec),
            "sr": int(sr),
            "chunk_sec": float(self.chunk_sec),
            "overlap_ms": float(self.overlap_ms),
        }
        return per_second

    def _ensure_wav(self, video_path: str) -> str:
        """Ensure an extracted WAV exists for audio processing."""
        ext = os.path.splitext(video_path)[1].lower()
        if ext in {".wav", ".flac"}:
            return video_path

        try:
            import imageio_ffmpeg
        except Exception as e:
            raise RuntimeError("音频提取需要 imageio-ffmpeg") from e

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        temp_wav = "_temp_audio_extract.wav"
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            video_path,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(self.sr),
            "-ac",
            "1",
            temp_wav,
        ]

        import subprocess

        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return temp_wav

    def _chunk_audio(self, y: np.ndarray, sr: int) -> List[AudioChunk]:
        """Split audio into overlapping chunks."""
        overlap = self.overlap_ms / 1000.0
        step = max(self.chunk_sec - overlap, 1e-3)
        chunk_len = int(round(self.chunk_sec * sr))
        step_len = int(round(step * sr))
        chunks: List[AudioChunk] = []
        start = 0
        while start < len(y):
            end = start + chunk_len
            samples = y[start:end]
            if samples.size == 0:
                break
            if samples.size < chunk_len:
                pad = np.zeros((chunk_len - samples.size,), dtype=np.float32)
                samples = np.concatenate([samples.astype(np.float32), pad], axis=0)
            else:
                samples = samples.astype(np.float32)
            start_sec = float(start / sr)
            end_sec = float(min(end, len(y)) / sr)
            chunks.append(AudioChunk(start_sec=start_sec, end_sec=end_sec, samples=samples))
            start += step_len
        return chunks

    def _extract_embeddings_and_pitch(self, chunks: List[AudioChunk], sr: int) -> Tuple[List[List[float]], List[float]]:
        """Extract Wav2Vec2 embeddings and pitch per chunk."""
        embeddings: List[List[float]] = []
        pitches: List[float] = []

        # 1. Extract Embeddings (Optional)
        if self.use_wav2vec:
            processor, model = self._get_wav2vec2()
            inputs_list = [c.samples for c in chunks]
            bs = self.batch_size
            with torch.no_grad():
                for i in range(0, len(inputs_list), bs):
                    if i == 0 or (i // bs) % 10 == 0:
                        self.logger.info("音频嵌入提取进度: %d/%d", min(i, len(inputs_list)), len(inputs_list))
                    batch = inputs_list[i : i + bs]
                    processed = processor(batch, sampling_rate=sr, return_tensors="pt", padding=True)
                    input_values = processed.input_values.to(self.device)
                    attn = processed.attention_mask.to(self.device) if "attention_mask" in processed else None
                    out = model(input_values, attention_mask=attn)
                    hidden = out.last_hidden_state
                    if attn is None:
                        pooled = hidden.mean(dim=1)
                    else:
                        mask = attn.unsqueeze(-1).to(hidden.dtype)
                        pooled = (hidden * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1.0)
                    pooled = pooled.detach().float().cpu().numpy()
                    for row in pooled:
                        embeddings.append(row.astype(np.float32).tolist())
        else:
            # Fill with empty lists if disabled
            embeddings = [[] for _ in chunks]

        # 2. Extract Pitch (Always)
        for c in chunks:
            pitches.append(self._pitch(c.samples, sr))

        return embeddings, pitches

    def _get_wav2vec2(self):
        """Lazy-load Wav2Vec2 processor and model."""
        if self._processor is not None and self._model is not None:
            return self._processor, self._model

        try:
            from transformers import Wav2Vec2Model, Wav2Vec2Processor
        except Exception as e:
            raise RuntimeError("需要安装 transformers 才能使用 Wav2Vec2") from e

        self._processor = Wav2Vec2Processor.from_pretrained(self.model_name)
        self._model = Wav2Vec2Model.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()
        return self._processor, self._model

    def _align_to_seconds(self, per_chunk: List[Dict], duration_sec: float) -> OrderedDict:
        """Align chunk-level audio features onto a 1-second grid using interpolation."""
        timeline: OrderedDict = OrderedDict()
        n_sec = int(np.ceil(duration_sec))
        if n_sec <= 0:
            return timeline

        chunk_centers = np.array([
            0.5 * (c["start_sec"] + c["end_sec"]) for c in per_chunk
        ], dtype=np.float32)

        def pick_or_interp(t: float) -> Dict:
            idx = int(np.searchsorted(chunk_centers, t))
            if idx <= 0:
                return per_chunk[0]
            if idx >= len(per_chunk):
                return per_chunk[-1]
            left = per_chunk[idx - 1]
            right = per_chunk[idx]
            t0 = float(chunk_centers[idx - 1])
            t1 = float(chunk_centers[idx])
            if abs(t1 - t0) < 1e-6:
                w = 0.0
            else:
                w = float((t - t0) / (t1 - t0))
            emb0 = np.array(left["embedding"], dtype=np.float32)
            emb1 = np.array(right["embedding"], dtype=np.float32)
            emb = (1.0 - w) * emb0 + w * emb1
            intensity = (1.0 - w) * float(left["intensity"]) + w * float(right["intensity"]) 
            pitch = (1.0 - w) * float(left["pitch"]) + w * float(right["pitch"]) 
            return {
                "embedding": emb.astype(np.float32).tolist(),
                "intensity": float(intensity),
                "pitch": float(pitch),
            }

        for sec in range(n_sec):
            t = float(sec + 0.5)
            v = pick_or_interp(t)
            timeline[float(sec)] = {
                "embedding": v["embedding"],
                "intensity": float(v["intensity"]),
                "pitch": float(v["pitch"]),
            }
        return timeline

    def _rms(self, x: np.ndarray) -> float:
        """Compute RMS energy of a signal."""
        x = x.astype(np.float32)
        return float(np.sqrt(np.mean(np.square(x)) + 1e-12))

    def _minmax(self, x: np.ndarray) -> np.ndarray:
        """Min-max normalize a 1D array to [0, 1]."""
        if x.size == 0:
            return x
        lo = float(np.min(x))
        hi = float(np.max(x))
        if hi - lo < 1e-12:
            return np.zeros_like(x)
        return (x - lo) / (hi - lo)

    def _pitch(self, x: np.ndarray, sr: int) -> float:
        """Estimate pitch using librosa.yin and return a robust summary."""
        try:
            f0 = librosa.yin(x.astype(np.float32), fmin=50, fmax=400, sr=sr)
            f0 = f0[np.isfinite(f0)]
            if f0.size == 0:
                return 0.0
            return float(np.median(f0))
        except Exception:
            return 0.0

    def _resolve_device(self, device_cfg: str) -> torch.device:
        """Resolve computation device based on config and CUDA availability."""
        if str(device_cfg).lower() == "cpu":
            return torch.device("cpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
