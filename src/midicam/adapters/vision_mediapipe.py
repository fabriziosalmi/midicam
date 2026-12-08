"""Lazy-loaded MediaPipe HandLandmarker adapter (zero RAM/startup cost in paper1 mode)."""

from __future__ import annotations

import math
import os
import shutil
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from midicam.domain.models import HandFeatures

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
_MIN_MODEL_BYTES = 1_000_000


def default_model_path() -> Path:
    """Resolve model path: repo-local models/ if present, else macOS ~/Library/Caches/midicam."""
    local_candidate = Path(__file__).resolve().parents[3] / "models" / "hand_landmarker.task"
    if local_candidate.exists() and local_candidate.stat().st_size > _MIN_MODEL_BYTES:
        return local_candidate
    if sys.platform == "darwin":
        cache_dir = Path.home() / "Library" / "Caches" / "midicam"
    else:
        cache_dir = Path.home() / ".cache" / "midicam"
    return cache_dir / "hand_landmarker.task"


DEFAULT_MODEL_PATH = default_model_path()


def ensure_model(model_path: Path | None = None) -> Path:
    target = model_path if model_path is not None else default_model_path()
    if target.exists() and target.stat().st_size > _MIN_MODEL_BYTES:
        return target
    if not MODEL_URL.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS model URL: {MODEL_URL}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".part")
    print(f"Downloading MediaPipe HandLandmarker model to {target}...")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out)
        if tmp_path.stat().st_size <= _MIN_MODEL_BYTES:
            raise RuntimeError(f"Downloaded model too small ({tmp_path.stat().st_size} bytes)")
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def extract_hand_features(landmarks) -> HandFeatures:
    wrist = landmarks[0]
    thumb_ip = landmarks[3]
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    middle_mcp = landmarks[9]
    pinky_mcp = landmarks[17]

    palm_x = 0.5 * (wrist.x + middle_mcp.x)
    palm_y = 0.5 * (wrist.y + middle_mcp.y)

    x_norm = max(0.0, min(1.0, (palm_x - 0.10) / 0.80))
    y_norm = max(0.0, min(1.0, (0.90 - palm_y) / 0.80))

    palm_scale = math.hypot(middle_mcp.x - wrist.x, middle_mcp.y - wrist.y)
    pinch_dist = math.hypot(thumb_tip.x - index_tip.x, thumb_tip.y - index_tip.y)
    pinch_ratio = pinch_dist / max(palm_scale, 1e-4)
    pinch_norm = max(0.0, min(1.0, (pinch_ratio - 0.18) / 0.95))

    finger_up: list[bool] = []
    for tip_i, pip_i in ((8, 6), (12, 10), (16, 14), (20, 18)):
        tip = landmarks[tip_i]
        pip = landmarks[pip_i]
        is_up = math.hypot(tip.x - wrist.x, tip.y - wrist.y) > math.hypot(pip.x - wrist.x, pip.y - wrist.y) * 1.12
        finger_up.append(is_up)
    extended_4 = sum(1 for u in finger_up if u)

    d_thumb_tip = math.hypot(thumb_tip.x - pinky_mcp.x, thumb_tip.y - pinky_mcp.y)
    d_thumb_ip = math.hypot(thumb_ip.x - pinky_mcp.x, thumb_ip.y - pinky_mcp.y)
    thumb_up = 1 if d_thumb_tip > d_thumb_ip * 1.12 else 0

    is_fist = extended_4 == 0
    fingers = 0 if is_fist else (extended_4 + thumb_up)

    return HandFeatures(
        x=x_norm,
        y=y_norm,
        pinch=pinch_norm,
        is_pinched=pinch_norm < 0.22,
        is_fist=is_fist,
        fingers=fingers,
        finger_bits=(finger_up[0], finger_up[1], finger_up[2], finger_up[3]),
    )


class MediaPipeHandAdapter:
    """Initializes LiteRT/XNNPACK only on first detect() call."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = model_path
        self._mp = None
        self._landmarker = None

    def _ensure_loaded(self) -> None:
        if self._landmarker is not None:
            return
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        path = ensure_model(self.model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._mp = mp
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def detect(
        self,
        mirrored_bgr: np.ndarray,
        ts_ms: int,
        flip_hands: bool = False,
    ) -> tuple[dict[str, HandFeatures], dict[str, object]]:
        self._ensure_loaded()
        rgb = cv2.cvtColor(mirrored_bgr, cv2.COLOR_BGR2RGB)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_img, ts_ms)

        feats: dict[str, HandFeatures] = {}
        lms: dict[str, object] = {}
        if result.hand_landmarks:
            for lm_list, handedness_list in zip(result.hand_landmarks, result.handedness, strict=False):
                raw_label = handedness_list[0].category_name if handedness_list else "Left"
                natural = "Left" if raw_label == "Right" else "Right"
                label = ("Left" if natural == "Right" else "Right") if flip_hands else natural
                feats[label] = extract_hand_features(lm_list)
                lms[label] = lm_list
        return feats, lms

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
