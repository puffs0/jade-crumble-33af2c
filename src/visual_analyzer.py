import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision.transforms import functional as F


@dataclass
class VisualFrameResult:
    """Container for a single-frame emotion prediction."""

    probs: np.ndarray
    confidence: float
    face_detected: bool


class VisualAnalyzer:
    """Analyze facial emotions from video frames and aggregate per second."""

    EMOTIONS = ["happy", "angry", "sad", "surprise", "fear", "disgust", "neutral"]
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    def __init__(self, cfg: dict, logger):
        """Initialize visual analyzer, load model, and prepare detectors."""
        self.cfg = cfg
        self.logger = logger
        self.device = self._resolve_device(cfg.get("system", {}).get("device", "auto"))
        self.sample_fps = float(cfg.get("visual", {}).get("processing", {}).get("sample_fps", 15))
        self.batch_size = int(cfg.get("visual", {}).get("processing", {}).get("batch_size", 32))
        self.temperature = float(cfg.get("visual", {}).get("processing", {}).get("softmax_temperature", 1.0))
        self.preprocess_workers = int(
            cfg.get("visual", {}).get("processing", {}).get(
                "preprocess_workers", cfg.get("system", {}).get("num_workers", 0)
            )
        )
        self.allow_dummy = bool(cfg.get("visual", {}).get("model", {}).get("allow_dummy", True))
        self.weights_path = cfg.get("visual", {}).get("model", {}).get("weights_path")
        self.max_retries = int(cfg.get("visual", {}).get("model", {}).get("load_retries", 3))
        self._face_detector = self._build_face_detector()
        self._model = self._load_model()
        self._model.eval()

    def analyze(self, video_path: str) -> OrderedDict:
        """Run visual analysis and return per-second results and metadata."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        duration_sec = float(frame_count / fps) if fps > 0 else 0.0
        if fps <= 0:
            fps = 25.0
            self.logger.warning("无法读取视频 FPS，使用默认 25")
            duration_sec = 0.0

        target_stride = max(int(round(fps / max(self.sample_fps, 1e-6))), 1)

        per_second: OrderedDict = OrderedDict()
        meta = {
            "fps": float(fps),
            "duration_sec": float(duration_sec),
            "sample_fps": float(min(fps, self.sample_fps)),
        }
        per_second["_meta"] = meta

        current_sec = 0
        frame_idx = 0
        sec_frames: List[np.ndarray] = []
        sec_faces: List[bool] = []

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            if frame_idx % target_stride != 0:
                frame_idx += 1
                continue

            t_sec = int(frame_idx / fps) if fps > 0 else 0
            if t_sec != current_sec:
                per_second[float(current_sec)] = self._aggregate_second(sec_frames, sec_faces)
                if current_sec > 0 and current_sec % 10 == 0:
                    self.logger.info("视觉分析进度: %ds", current_sec)
                sec_frames = []
                sec_faces = []
                current_sec = t_sec

            face_detected = self._detect_face(frame_bgr)
            sec_faces.append(face_detected)
            sec_frames.append(frame_bgr)

            frame_idx += 1

        if sec_frames:
            per_second[float(current_sec)] = self._aggregate_second(sec_frames, sec_faces)

        cap.release()
        self.logger.info("视觉分析完成")
        return per_second

    def _aggregate_second(self, frames_bgr: List[np.ndarray], face_flags: List[bool]) -> Dict:
        """Aggregate frame-level predictions to a per-second summary."""
        if not frames_bgr:
            probs = np.full((7,), 1.0 / 7.0, dtype=np.float32)
            return {
                "emotion": "neutral",
                "probs": probs.tolist(),
                "confidence": float(1.0 / 7.0),
                "face_occluded": True,
            }

        results = self._infer_batch(frames_bgr)
        probs_stack = np.stack([r.probs for r in results], axis=0)
        probs_mean = probs_stack.mean(axis=0)
        probs_mean = probs_mean / max(probs_mean.sum(), 1e-12)
        idx = int(np.argmax(probs_mean))
        confidence = float(np.max(probs_mean))
        face_ratio = float(np.mean(np.array(face_flags, dtype=np.float32)))
        face_occluded = bool(face_ratio < 0.5)
        return {
            "emotion": self.EMOTIONS[idx],
            "probs": probs_mean.astype(np.float32).tolist(),
            "confidence": confidence,
            "face_occluded": face_occluded,
        }

    def _infer_batch(self, frames_bgr: List[np.ndarray]) -> List[VisualFrameResult]:
        """Run model inference for a list of frames with batching and OOM fallback."""
        outputs: List[VisualFrameResult] = []
        if isinstance(self._model, _DummyVisualModel):
            for _ in frames_bgr:
                probs = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                outputs.append(VisualFrameResult(probs=probs, confidence=1.0, face_detected=True))
            return outputs

        if self.preprocess_workers and self.preprocess_workers > 0:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=self.preprocess_workers) as ex:
                tensors = list(ex.map(self._preprocess_frame, frames_bgr))
        else:
            tensors = [self._preprocess_frame(f) for f in frames_bgr]
        batch = torch.stack(tensors, dim=0)

        bs = self.batch_size
        start = 0
        with torch.no_grad():
            while start < batch.shape[0]:
                end = min(start + bs, batch.shape[0])
                try:
                    logits = self._model(batch[start:end].to(self.device, non_blocking=True))
                    probs = torch.softmax(logits / self.temperature, dim=-1)
                    probs_np = probs.detach().float().cpu().numpy()
                    for p in probs_np:
                        outputs.append(
                            VisualFrameResult(
                                probs=p.astype(np.float32),
                                confidence=float(p.max()),
                                face_detected=True,
                            )
                        )
                    start = end
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    bs = max(bs // 2, 1)
                    if bs == 1:
                        raise
        return outputs

    def _preprocess_frame(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """Preprocess a BGR frame to a normalized 224x224 float32 tensor."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(frame_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(img).permute(2, 0, 1).contiguous().float() / 255.0
        tensor = F.normalize(tensor, mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD)
        return tensor

    def _build_face_detector(self) -> Optional[cv2.CascadeClassifier]:
        """Build an OpenCV Haar cascade face detector."""
        try:
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            detector = cv2.CascadeClassifier(path)
            if detector.empty():
                return None
            return detector
        except Exception:
            return None

    def _detect_face(self, frame_bgr: np.ndarray) -> bool:
        """Detect whether a face is present in the frame."""
        if self._face_detector is None:
            return True
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        return len(faces) > 0

    def _load_model(self) -> nn.Module:
        """Load ResNet-18 based expression model with 7-class head."""
        if not self.weights_path and self.allow_dummy:
            self.logger.warning("未提供视觉模型权重，使用 Dummy 视觉模型")
            return _DummyVisualModel()

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
                model.fc = nn.Linear(model.fc.in_features, 7)
                if self.weights_path:
                    state = torch.load(self.weights_path, map_location="cpu")
                    if isinstance(state, dict) and "state_dict" in state:
                        state = state["state_dict"]
                    model.load_state_dict(state, strict=False)
                model.to(self.device)
                return model
            except Exception as e:
                last_err = e
                self.logger.warning("视觉模型加载失败，重试 %d/%d: %s", attempt, self.max_retries, e)
                time.sleep(0.5 * attempt)

        if self.allow_dummy:
            self.logger.warning("视觉模型加载失败，切换 Dummy: %s", last_err)
            return _DummyVisualModel()
        raise RuntimeError("视觉模型加载失败") from last_err

    def _resolve_device(self, device_cfg: str) -> torch.device:
        """Resolve computation device based on config and CUDA availability."""
        if str(device_cfg).lower() == "cpu":
            return torch.device("cpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")


class _DummyVisualModel(nn.Module):
    """Fallback model that always predicts neutral."""

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        logits = torch.zeros((batch, 7), dtype=torch.float32, device=x.device)
        logits[:, 6] = 10.0
        return logits
