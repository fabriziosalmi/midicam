"""ArUco Paper Pad adapter with CLAHE contrast preprocessing, subpix refinement, and cadence skipping."""

from __future__ import annotations

import cv2
import numpy as np

from midicam.domain.models import (
    MARKER_CENTERS_MM,
    SCALE_PX_PER_MM,
    WARP_H,
    WARP_W,
    PaperConfig,
    PaperPad,
    build_v3_pads,
)


def _create_tuned_detector() -> cv2.aruco.ArucoDetector:
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    # Tuned for angled desk cameras & uneven indoor lighting
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 29
    params.adaptiveThreshWinSizeStep = 6
    params.minMarkerPerimeterRate = 0.02
    params.polygonalApproxAccuracyRate = 0.05
    return cv2.aruco.ArucoDetector(aruco_dict, params)


class ArucoPaperAdapter:
    """Detects 4 ArUco corner markers (with CLAHE boost), warps A4 sheet, and tracks hits."""

    def __init__(self, config: PaperConfig | None = None) -> None:
        self.cfg = config or PaperConfig()
        self.detector = _create_tuned_detector()
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self.pads, self.chaos_rect = build_v3_pads()

        self.homography: np.ndarray | None = None
        self.bg_gray: np.ndarray | None = None
        self.locked_markers: int = 0
        self._frame_idx: int = 0
        self._last_corners: tuple = ()
        self._last_ids: np.ndarray | None = None
        self._last_hit: dict[str, float] = {}
        self._active_flash: dict[str, float] = {}
        self._held_state: dict[str, bool] = {}
        self.chaos_active = False
        self.chaos_xy: tuple[float, float] | None = None

    def reset_calibration(self) -> None:
        self.homography = None
        self.bg_gray = None
        self.locked_markers = 0
        self._frame_idx = 0

    def reset_background(self) -> None:
        self.bg_gray = None

    def toggle_mode(self) -> str:
        self.cfg.trigger_mode = "mute" if self.cfg.trigger_mode == "trigger" else "trigger"
        return self.cfg.trigger_mode

    def toggle_clahe(self) -> bool:
        self.cfg.use_clahe = not self.cfg.use_clahe
        return self.cfg.use_clahe

    def _detect_markers(self, gray: np.ndarray) -> tuple[tuple, np.ndarray | None, dict[int, np.ndarray]]:
        def _extract(corners, ids) -> dict[int, np.ndarray]:
            found: dict[int, np.ndarray] = {}
            if ids is not None:
                for c_arr, mid in zip(corners, ids.flatten(), strict=True):
                    m = int(mid)
                    if m in MARKER_CENTERS_MM:
                        found[m] = c_arr[0].mean(axis=0)
            return found

        if self.cfg.use_clahe:
            enhanced = self.clahe.apply(gray)
            c1, i1, _ = self.detector.detectMarkers(enhanced)
            f1 = _extract(c1, i1)
            if len(f1) == 4:
                return c1, i1, f1
            # Fallback to raw grayscale if CLAHE missed a marker
            c2, i2, _ = self.detector.detectMarkers(gray)
            f2 = _extract(c2, i2)
            return (c2, i2, f2) if len(f2) > len(f1) else (c1, i1, f1)

        c_raw, i_raw, _ = self.detector.detectMarkers(gray)
        return c_raw, i_raw, _extract(c_raw, i_raw)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        now: float,
    ) -> tuple[np.ndarray, list[PaperPad], dict[str, bool], tuple[float, float] | None, str]:
        self._frame_idx += 1
        vis_cam = frame_bgr.copy()

        # Performance optimization: once locked (4/4), re-run ArUco only every N frames
        should_detect = (
            self.homography is None
            or self.locked_markers < 4
            or (self._frame_idx % max(1, self.cfg.aruco_interval) == 0)
        )
        if should_detect:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            corners, ids, found = self._detect_markers(gray)
            self._last_corners, self._last_ids = corners, ids
            self.locked_markers = len(found)
            if len(found) == 4:
                src = np.array([found[i] for i in range(4)], dtype=np.float32)
                dst = np.array(
                    [
                        [MARKER_CENTERS_MM[i][0] * SCALE_PX_PER_MM, MARKER_CENTERS_MM[i][1] * SCALE_PX_PER_MM]
                        for i in range(4)
                    ],
                    dtype=np.float32,
                )
                H = cv2.getPerspectiveTransform(src, dst)
                self.homography = H if self.homography is None else (0.75 * self.homography + 0.25 * H)

        if self._last_ids is not None:
            cv2.aruco.drawDetectedMarkers(vis_cam, self._last_corners, self._last_ids)

        fired: list[PaperPad] = []
        momentary: dict[str, bool] = {"kill_low": False, "dub_throw": False}
        self.chaos_xy = None

        if self.homography is None:
            warped_vis = np.zeros((WARP_H, WARP_W, 3), dtype=np.uint8)
            cv2.putText(warped_vis, f"Markers found: {self.locked_markers}/4", (75, 265),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 190, 255), 2, cv2.LINE_AA)
            cv2.putText(warped_vis, "Point camera at A4 Paper Pad", (52, 305),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (180, 190, 200), 1, cv2.LINE_AA)
            clahe_txt = "CLAHE: ON" if self.cfg.use_clahe else "CLAHE: OFF"
            cv2.putText(warped_vis, f"{clahe_txt}  |  [V] Switch Cam", (78, 342),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (130, 145, 160), 1, cv2.LINE_AA)
            return self._compose(vis_cam, warped_vis), fired, momentary, None, f"SEARCHING ARUCO ({self.locked_markers}/4)"

        warped = cv2.warpPerspective(frame_bgr, self.homography, (WARP_W, WARP_H))
        # Gaussian (3,3) denoise cuts pixel sensor jitter before absdiff
        warped_gray = cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)

        if self.bg_gray is None:
            self.bg_gray = warped_gray.copy()
            return self._compose(vis_cam, warped), fired, momentary, None, "CALIBRATED BG"

        diff_map = np.abs(warped_gray - self.bg_gray)
        warped_vis = warped.copy()

        for pad in self.pads:
            x0, y0, x1, y1 = pad.rect_px
            mx = int((x1 - x0) * 0.16)
            my = int((y1 - y0) * 0.16)
            roi = diff_map[y0 + my:y1 - my, x0 + mx:x1 - mx]
            score = float(np.mean(roi)) if roi.size else 0.0
            area_frac = float(np.mean(roi > self.cfg.threshold)) if roi.size else 0.0
            active = (score > self.cfg.threshold) and (area_frac >= self.cfg.min_area)

            if pad.pad_id in ("kill_low", "dub_throw"):
                momentary[pad.pad_id] = active
                if active:
                    self._active_flash[pad.pad_id] = now + 0.12
            else:
                was_held = self._held_state.get(pad.pad_id, False)
                if active and not was_held and (now - self._last_hit.get(pad.pad_id, -10.0)) >= self.cfg.cooldown_sec:
                    fired.append(pad)
                    self._last_hit[pad.pad_id] = now
                    self._active_flash[pad.pad_id] = now + 0.22
                self._held_state[pad.pad_id] = active

            if score < self.cfg.threshold * 0.45:
                self.bg_gray[y0:y1, x0:x1] = 0.96 * self.bg_gray[y0:y1, x0:x1] + 0.04 * warped_gray[y0:y1, x0:x1]

            is_lit = now < self._active_flash.get(pad.pad_id, 0.0)
            if is_lit:
                col = (80, 255, 140) if pad.kind == "channel" else (60, 195, 255)
                roi_vis = warped_vis[y0:y1, x0:x1]
                tint = np.empty_like(roi_vis)
                tint[:] = col
                cv2.addWeighted(tint, 0.55, roi_vis, 0.45, 0, dst=roi_vis)
                cv2.rectangle(warped_vis, (x0, y0), (x1, y1), col, 2)
            else:
                cv2.rectangle(warped_vis, (x0, y0), (x1, y1), (70, 220, 120) if active else (100, 110, 120), 1)
            score_col = (60, 255, 140) if active else (120, 130, 140)
            cv2.putText(warped_vis, f"{int(score)}", (x1 - 24, y0 + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, score_col, 1, cv2.LINE_AA)

        cx0, cy0, cx1, cy1 = self.chaos_rect
        c_roi = diff_map[cy0 + 8:cy1 - 8, cx0 + 8:cx1 - 8]
        mask = c_roi > (self.cfg.threshold * 1.15)
        area_ratio = float(np.mean(mask)) if mask.size else 0.0
        if area_ratio > 0.03:
            ys, xs = np.nonzero(mask)
            norm_x = float(np.clip(np.mean(xs) / max(c_roi.shape[1] - 1, 1), 0.0, 1.0))
            norm_y = float(np.clip(1.0 - (np.mean(ys) / max(c_roi.shape[0] - 1, 1)), 0.0, 1.0))
            self.chaos_xy = (norm_x, norm_y)
            self.chaos_active = True
            px = cx0 + 8 + int(norm_x * (c_roi.shape[1] - 1))
            py = cy0 + 8 + int((1.0 - norm_y) * (c_roi.shape[0] - 1))
            cv2.circle(warped_vis, (px, py), 10, (60, 255, 180), 2, cv2.LINE_AA)
            cv2.rectangle(warped_vis, (cx0, cy0), (cx1, cy1), (60, 255, 180), 2)
        else:
            self.chaos_active = False
            if area_ratio < 0.005:
                self.bg_gray[cy0:cy1, cx0:cx1] = 0.96 * self.bg_gray[cy0:cy1, cx0:cx1] + 0.04 * warped_gray[cy0:cy1, cx0:cx1]
            cv2.rectangle(warped_vis, (cx0, cy0), (cx1, cy1), (110, 120, 130), 1)

        clahe_tag = "CLAHE" if self.cfg.use_clahe else "RAW"
        status = f"LOCK {self.locked_markers}/4 | {clahe_tag} | {self.cfg.trigger_mode.upper()}"
        return self._compose(vis_cam, warped_vis), fired, momentary, self.chaos_xy, status

    @staticmethod
    def _compose(cam_bgr: np.ndarray, warped_bgr: np.ndarray) -> np.ndarray:
        target_h = WARP_H
        scale = target_h / max(cam_bgr.shape[0], 1)
        cam_w = max(320, int(round(cam_bgr.shape[1] * scale)))
        cam_resized = cv2.resize(cam_bgr, (cam_w, target_h))
        return np.hstack([cam_resized, warped_bgr])
