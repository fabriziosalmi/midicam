"""Low-latency AVFoundation / OpenCV camera adapter with macOS device discovery."""

from __future__ import annotations

import json
import subprocess
import sys
import time

import cv2
import numpy as np


def list_macos_cameras() -> list[dict[str, str]]:
    """Return macOS camera metadata via system_profiler (best-effort, non-blocking)."""
    if sys.platform != "darwin":
        return []
    try:
        proc = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        payload = json.loads(proc.stdout)
        entries = payload.get("SPCameraDataType", [])
        return [
            {
                "name": str(item.get("_name", "Unknown Camera")),
                "model_id": str(item.get("spcamera_model-id", "")),
                "unique_id": str(item.get("spcamera_unique-id", "")),
            }
            for item in entries
            if isinstance(item, dict)
        ]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


class AvFoundationCamera:
    """Manages webcam capture, auto-preferring external cam (index 1) on macOS."""

    def __init__(self, camera_arg: str = "auto", width: int = 960, height: int = 540) -> None:
        self.width = width
        self.height = height
        self._backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        self._closed = False
        self.cap, self.cam_idx = self._open_auto(camera_arg)

    def _open_index(self, idx: int, retry_auth: bool = True) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(idx, self._backend)
        if not cap.isOpened() and retry_auth and sys.platform == "darwin":
            print("Waiting for macOS Camera permission dialog (System Settings -> Privacy & Security -> Camera)...")
            for _ in range(15):
                time.sleep(0.5)
                cap.release()
                cap = cv2.VideoCapture(idx, self._backend)
                if cap.isOpened():
                    break
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return cap

    def _open_auto(self, camera_arg: str) -> tuple[cv2.VideoCapture, int]:
        if camera_arg == "auto":
            cap1 = self._open_index(1, retry_auth=False)
            if cap1.isOpened():
                ok, _ = cap1.read()
                if ok:
                    return cap1, 1
            cap1.release()
            return self._open_index(0, retry_auth=True), 0
        try:
            idx = int(camera_arg)
        except ValueError as exc:
            raise ValueError(f"Invalid --camera value '{camera_arg}': expected 'auto' or an integer index") from exc
        if idx < 0:
            raise ValueError(f"Invalid --camera index {idx}: must be >= 0")
        return self._open_index(idx, retry_auth=True), idx

    def is_opened(self) -> bool:
        return not self._closed and self.cap.isOpened()

    def read(self) -> tuple[bool, np.ndarray]:
        return self.cap.read()

    def cycle(self) -> bool:
        for step in range(1, 4):
            cand = (self.cam_idx + step) % 4
            new_cap = self._open_index(cand, retry_auth=False)
            if new_cap.isOpened():
                ok, _ = new_cap.read()
                if ok:
                    self.cap.release()
                    self.cap = new_cap
                    self.cam_idx = cand
                    return True
            new_cap.release()
        return False

    def close(self) -> None:
        if not self._closed:
            self.cap.release()
            self._closed = True
