"""OpenCV HUD and interactive mouse ControlDock adapter."""

from __future__ import annotations

import cv2
import numpy as np

from midicam.domain.dj_engine import DjControllerEngine
from midicam.domain.models import CHANNEL_NAMES, PRESET_BARS, PRESET_TITLES, PaperConfig
from midicam.domain.ports import MidiOutputPort

WINDOW_NAME = "MidiCam DJ - OldSchoolBox Air Controller"
DOCK_H = 80

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class ControlDock:
    """Interactive bottom fader & button strip rendered natively into the OpenCV window."""

    def __init__(self, paper_cfg: PaperConfig, midi_out: MidiOutputPort) -> None:
        self.cfg = paper_cfg
        self.midi = midi_out
        self.dragging: str | None = None
        self.pending_action: str | None = None
        self._slider_rects: dict[str, tuple[int, int, int, int, float, float]] = {}
        self._btn_rects: dict[str, tuple[int, int, int, int]] = {}

    def on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            for name, (x0, y0, x1, y1, lo, hi) in self._slider_rects.items():
                if x0 - 6 <= x <= x1 + 6 and y0 - 6 <= y <= y1 + 6:
                    self.dragging = name
                    self._apply_slider(name, x, x0, x1, lo, hi)
                    return
            for name, (x0, y0, x1, y1) in self._btn_rects.items():
                if x0 <= x <= x1 and y0 <= y <= y1:
                    self.pending_action = name
                    return
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging is not None:
            rect = self._slider_rects.get(self.dragging)
            if rect is not None:
                x0, _, x1, _, lo, hi = rect
                self._apply_slider(self.dragging, x, x0, x1, lo, hi)
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = None

    def _apply_slider(self, name: str, x: int, x0: int, x1: int, lo: float, hi: float) -> None:
        t = max(0.0, min(1.0, (x - x0) / max(x1 - x0, 1)))
        val = lo + t * (hi - lo)
        if name == "thresh":
            self.cfg.threshold = round(val, 1)
        elif name == "area":
            self.cfg.min_area = round(val, 2)
        elif name == "cooldown":
            self.cfg.cooldown_sec = round(val / 1000.0, 3)
        elif name == "smooth":
            self.midi.alpha = round(val, 2)

    def append_dock(self, canvas: np.ndarray, cam_idx: int) -> np.ndarray:
        h, w = canvas.shape[:2]
        dock = np.full((DOCK_H, w, 3), (18, 22, 28), dtype=np.uint8)
        cv2.line(dock, (0, 0), (w, 0), (55, 68, 86), 1)

        self._slider_rects.clear()
        self._btn_rects.clear()

        sliders_w = int(w * 0.56)
        pad = 10
        sw = max(80, (sliders_w - pad * 5) // 4)
        specs = (
            ("thresh",   "THRESH",   self.cfg.threshold,             10.0,  75.0, f"{self.cfg.threshold:4.0f}"),
            ("area",     "AREA %",   self.cfg.min_area,               0.05,  0.55, f"{int(self.cfg.min_area * 100):2d}%"),
            ("cooldown", "COOLDOWN", self.cfg.cooldown_sec * 1000.0, 60.0, 450.0, f"{int(self.cfg.cooldown_sec * 1000):3d}ms"),
            ("smooth",   "SMOOTH",   self.midi.alpha,                0.05,  1.00, f"{self.midi.alpha:4.2f}"),
        )
        for i, (key, label, cur, lo, hi, val_txt) in enumerate(specs):
            x0 = pad + i * (sw + pad)
            x1 = x0 + sw
            by0, by1 = 38, 56
            cv2.putText(dock, label, (x0, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (165, 178, 195), 1, cv2.LINE_AA)
            cv2.putText(dock, val_txt, (x1 - 42, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 255, 160), 1, cv2.LINE_AA)
            cv2.rectangle(dock, (x0, by0), (x1, by1), (40, 48, 60), -1)
            t = max(0.0, min(1.0, (cur - lo) / max(hi - lo, 1e-4)))
            fx = x0 + int(t * sw)
            cv2.rectangle(dock, (x0, by0), (fx, by1), (60, 195, 255), -1)
            cv2.rectangle(dock, (max(x0, fx - 3), by0 - 2), (min(x1, fx + 3), by1 + 2), (240, 245, 250), -1)
            cv2.rectangle(dock, (x0, by0), (x1, by1), (75, 90, 110), 1)
            self._slider_rects[key] = (x0, h + by0, x1, h + by1, lo, hi)

        bx_start = sliders_w + 6
        avail_w = max(240, w - bx_start - 10)
        btns = (
            ("mode",  "TRIG" if self.cfg.trigger_mode == "trigger" else "MUTE"),
            ("clahe", "CLAHE" if self.cfg.use_clahe else "RAW"),
            ("bg",    "BG"),
            ("lock",  "LOCK"),
            ("cam",   f"CAM{cam_idx}"),
            ("snap",  "SNAP"),
        )
        bgap = 5
        bw = max(40, (avail_w - bgap * (len(btns) - 1)) // len(btns))
        for i, (key, lbl) in enumerate(btns):
            x0 = bx_start + i * (bw + bgap)
            x1 = min(w - 8, x0 + bw)
            y0, y1 = 22, 58
            is_hi = (key == "mode" and self.cfg.trigger_mode == "trigger") or (key == "clahe" and self.cfg.use_clahe)
            col = (44, 112, 78) if is_hi else (38, 46, 58)
            cv2.rectangle(dock, (x0, y0), (x1, y1), col, -1)
            cv2.rectangle(dock, (x0, y0), (x1, y1), (95, 115, 140), 1)
            cv2.putText(dock, lbl, (x0 + 5, y0 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (235, 240, 245), 1, cv2.LINE_AA)
            self._btn_rects[key] = (x0, h + y0, x1, h + y1)

        return np.vstack([canvas, dock])


def draw_hand_overlay(frame: np.ndarray, landmarks, hand_label: str, status: str, is_fist: bool) -> None:
    h, w = frame.shape[:2]
    color = (80, 255, 160) if hand_label == "Right" else (60, 185, 255)
    if is_fist or "KILL" in status or "FREEZE" in status:
        color = (70, 95, 255)

    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(frame, pt, 3, (240, 240, 240), -1, cv2.LINE_AA)

    cv2.line(frame, pts[4], pts[8], (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(frame, pts[4], 6, color, -1, cv2.LINE_AA)
    cv2.circle(frame, pts[8], 6, color, -1, cv2.LINE_AA)

    tag = f"{hand_label[0]}: {status}" if status else hand_label[0]
    wx, wy = pts[0]
    cv2.putText(frame, tag, (max(8, wx - 20), min(h - 95, wy + 28)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)


def draw_hand_hud(
    frame: np.ndarray,
    port_name: str,
    engine: DjControllerEngine,
    paused: bool,
    fps: float,
    midi_out: MidiOutputPort,
    flash_text: str,
) -> None:
    h, w = frame.shape[:2]
    preset = engine.preset
    top_h = min(44, h)
    bot_y = max(0, h - 88)
    for strip in (frame[:top_h], frame[bot_y:]):
        if strip.size:
            dark = np.full_like(strip, (14, 16, 20))
            cv2.addWeighted(dark, 0.78, strip, 0.22, 0, dst=strip)

    status_color = (60, 80, 255) if paused else (80, 255, 140)
    status_txt = "PAUSED" if paused else f"LIVE | {midi_out.last_tx}"
    title = PRESET_TITLES.get(preset, preset)
    if preset == "gridlock":
        title += f" [QNT:{engine.gridlock_div_name()}]"
    elif preset == "kick303" and engine.kick303_isolated:
        title += " [ISOLATED]"
    header = f"MidiCam DJ -> [{port_name}]  |  {title}  |  {fps:4.1f} FPS"
    cv2.putText(frame, header, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (225, 230, 235), 1, cv2.LINE_AA)
    cv2.putText(frame, status_txt, (w - 220, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, status_color, 2, cv2.LINE_AA)

    if flash_text:
        cv2.putText(frame, flash_text, (14, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.76, (80, 240, 255), 2, cv2.LINE_AA)

    bars = PRESET_BARS.get(preset, ())
    if preset == "gridlock":
        pad = 10
        cell_w = max(70, (w - pad * 9) // 8)
        for ch in range(8):
            x0 = pad + ch * (cell_w + pad)
            y0 = h - 72
            muted = bool((engine.gridlock_mask >> ch) & 1)
            hand_col = (60, 185, 255) if ch < 4 else (80, 255, 160)
            fill = (35, 38, 45) if muted else hand_col
            txt_col = (120, 125, 135) if muted else (12, 16, 20)
            cv2.rectangle(frame, (x0, y0 + 6), (x0 + cell_w, y0 + 42), fill, -1)
            cv2.rectangle(frame, (x0, y0 + 6), (x0 + cell_w, y0 + 42), hand_col, 1)
            cv2.putText(frame, CHANNEL_NAMES[ch], (x0 + 8, y0 + 29),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, txt_col, 2 if not muted else 1, cv2.LINE_AA)
    elif bars:
        pad = 12
        bar_w = max(80, (w - pad * (len(bars) + 1)) // len(bars))
        for i, b in enumerate(bars):
            x0 = pad + i * (bar_w + pad)
            y0 = h - 74
            val = midi_out.last_value(b.cc)
            fill_w = int((val / 127.0) * bar_w)
            bar_col = (80, 255, 160) if b.hand == "Right" else (60, 185, 255)
            cv2.putText(frame, f"{b.label} (CC{b.cc})", (x0, y0 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (215, 220, 225), 1, cv2.LINE_AA)
            cv2.rectangle(frame, (x0, y0 + 22), (x0 + bar_w, y0 + 38), (45, 50, 58), -1)
            cv2.rectangle(frame, (x0, y0 + 22), (x0 + fill_w, y0 + 38), bar_col, -1)
            cv2.putText(frame, f"{val:3d}", (x0 + bar_w - 30, y0 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, bar_col, 1, cv2.LINE_AA)
    else:
        info = "LIVE ARRANGEMENT (Ch16): Left 1-4F=Scene A-D, Fist=Fill | Right 1-4F=Mute Kick/Snare/Bass/Acid, 5F High=Kick Solo"
        cv2.putText(frame, info, (14, h - 46), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 235, 255), 1, cv2.LINE_AA)

    help_line = "Keys: [1-7] Preset  [L] Learn  [G] GridDiv  [I] IsoKick303  [X] SwapL/R  [SPACE] Play  [F] Fill  [P] Pause  [R] Reset  [Q] Quit"
    cv2.putText(frame, help_line, (14, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 158, 168), 1, cv2.LINE_AA)
