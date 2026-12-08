"""Composition root wiring hexagonal adapters to domain engines."""

from __future__ import annotations

import argparse
import importlib.resources
import platform
import shutil
import signal
import sys
import time
from pathlib import Path

from midicam import __version__
from midicam.domain.models import (
    CC_BASS2_CUTOFF,
    CC_DJ_FILTER,
    CC_DUB_THROW,
    CC_KICK_TUNE,
    CC_REVERB_MIX,
    MARKER_CENTERS_MM,
    NOTE_FILL,
    NOTE_PLAY,
    PRESET_ORDER,
    PRESET_TITLES,
    SCALE_PX_PER_MM,
    WARP_H,
    WARP_W,
    HandFeatures,
    PaperConfig,
)


def _resolve_model_path(model_arg: Path | None) -> Path:
    if model_arg is not None:
        return model_arg
    local_candidate = Path(__file__).resolve().parents[2] / "models" / "hand_landmarker.task"
    if local_candidate.exists() and local_candidate.stat().st_size > 1_000_000:
        return local_candidate
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "midicam" / "hand_landmarker.task"
    return Path.home() / ".cache" / "midicam" / "hand_landmarker.task"


def run_self_test(model_path: Path, port_name: str) -> int:
    """Headless verification: MediaPipe, CoreMIDI, all 8 presets, and low-contrast CLAHE ArUco."""
    import cv2
    import numpy as np

    from midicam.adapters.midi_coremidi import CoreMidiAdapter
    from midicam.adapters.vision_aruco import ArucoPaperAdapter
    from midicam.adapters.vision_mediapipe import MediaPipeHandAdapter
    from midicam.domain.dj_engine import DjControllerEngine

    mp_adapter = MediaPipeHandAdapter(model_path)
    try:
        dummy = np.zeros((240, 320, 3), dtype=np.uint8)
        feats, _ = mp_adapter.detect(dummy, 1)
        assert feats == {}, "Expected 0 hands on black frame"
    finally:
        mp_adapter.close()

    midi_out = CoreMidiAdapter(port_name, alpha=1.0)
    try:
        eng = DjControllerEngine(midi_out, preset="buildup")
        eng.step({"Right": HandFeatures(0.8, 1.0, 0.1, True, False, 5)}, 1.0, False)
        assert midi_out.last_value(CC_DJ_FILTER) == 127
        assert midi_out.last_value(CC_DUB_THROW) == 127
        _, flash = eng.step({}, 1.1, False)
        assert midi_out.last_value(CC_DJ_FILTER) == 64
        assert midi_out.last_value(CC_REVERB_MIX) == 0
        assert midi_out.last_value(CC_DUB_THROW) == 0
        assert "DROP" in flash

        eng.set_preset("acid303")
        eng.step({"Right": HandFeatures(0.75, 0.6, 0.5, False, False, 5)}, 2.0, False)
        frozen = midi_out.last_value(CC_BASS2_CUTOFF)
        st, _ = eng.step({"Right": HandFeatures(0.1, 0.1, 0.1, True, True, 0)}, 2.1, False)
        assert st["Right"] == "FREEZE" and midi_out.last_value(CC_BASS2_CUTOFF) == frozen

        eng.set_preset("tekno")
        eng.step({"Right": HandFeatures(0.53, 0.5, 0.2, False, False, 5)}, 3.0, False)
        assert midi_out.last_value(CC_DJ_FILTER) == 64

        eng.set_preset("arrange")
        _, f1 = eng.step({"Left": HandFeatures(0.5, 0.5, 0.8, False, False, 2)}, 4.0, False)
        _, f2 = eng.step({"Left": HandFeatures(0.5, 0.5, 0.8, False, False, 2)}, 4.4, False)
        assert f1 == "" and "SCENE B" in f2

        eng.set_preset("gridlock")
        assert eng.cycle_gridlock_div() == "1/2B"
        eng.step({
            "Left":  HandFeatures(0.5, 0.5, 0.5, False, False, 1, (True, False, False, False)),
            "Right": HandFeatures(0.5, 0.5, 0.5, False, False, 1, (False, False, False, True)),
        }, 5.0, False)
        assert eng.gridlock_mask == 0b01111110

        eng.set_preset("kick303")
        eng.step({
            "Left":  HandFeatures(0.8, 0.9, 0.4, False, False, 5),
            "Right": HandFeatures(0.7, 0.8, 0.6, False, False, 5),
        }, 6.0, False)
        assert midi_out.last_value(CC_KICK_TUNE) > 100
        assert midi_out.last_value(CC_BASS2_CUTOFF) > 80
        assert eng.toggle_kick303_isolate() is True

        # Low-contrast synthetic ArUco v3 sheet (gray range 115..160) -> verifies CLAHE + hit onset
        pt = ArucoPaperAdapter(PaperConfig(threshold=18.0, min_area=0.10, use_clahe=True))
        sheet = np.full((WARP_H, WARP_W, 3), 160, dtype=np.uint8)
        adict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for mid, (mx, my) in MARKER_CENTERS_MM.items():
            m_img = cv2.aruco.generateImageMarker(adict, mid, 32)
            low_c = np.where(m_img == 0, 115, 160).astype(np.uint8)
            x0, y0 = int(mx * SCALE_PX_PER_MM) - 16, int(my * SCALE_PX_PER_MM) - 16
            sheet[y0:y0 + 32, x0:x0 + 32] = cv2.cvtColor(low_c, cv2.COLOR_GRAY2BGR)
        pt.process_frame(sheet, 7.0)
        assert pt.homography is not None and pt.locked_markers == 4

        hit_sheet = sheet.copy()
        kx0, ky0, kx1, ky1 = pt.pads[0].rect_px
        cv2.rectangle(hit_sheet, (kx0 + 8, ky0 + 8), (kx1 - 8, ky1 - 8), (20, 20, 20), -1)
        _, fired, _, _, _ = pt.process_frame(hit_sheet, 7.2)
        assert any(p.pad_id == "ch_0" for p in fired), f"Expected KICK hit, got {fired}"
    finally:
        midi_out.close()

    print(f"SELF-TEST PASS: port='{port_name}', presets=8/8, low-contrast CLAHE ArUco=4/4")
    return 0


def export_paper_pad(dest: Path) -> Path:
    """Copy the bundled A4 ArUco Paper Pad SVG to `dest`."""
    svg_res = importlib.resources.files("midicam.assets").joinpath("oldschoolbox-paper-pad-a4.svg")
    target = dest / "oldschoolbox-paper-pad-a4.svg" if dest.is_dir() else dest
    target.parent.mkdir(parents=True, exist_ok=True)
    with importlib.resources.as_file(svg_res) as src_path:
        shutil.copyfile(src_path, target)
    return target


def run_doctor(model_path: Path, port_name: str) -> int:
    """Print macOS environment, CoreMIDI, camera, and asset diagnostics."""
    import cv2

    from midicam.adapters.camera_avf import list_macos_cameras
    from midicam.adapters.midi_coremidi import CoreMidiAdapter, list_midi_ports

    print(f"MidiCam Doctor v{__version__}")
    print(f"  OS:        {platform.system()} {platform.release()} ({platform.machine()})")
    if sys.platform == "darwin":
        mac_ver = platform.mac_ver()[0]
        if mac_ver:
            print(f"  macOS:     {mac_ver}")
    print(f"  Python:    {platform.python_version()}")
    print(f"  OpenCV:    {cv2.__version__}")

    ok = True
    try:
        import mediapipe as mp

        print(f"  MediaPipe: {getattr(mp, '__version__', 'installed')}")
    except Exception as exc:
        print(f"  MediaPipe: ERROR ({exc})")
        ok = False

    if model_path.exists():
        size_mb = model_path.stat().st_size / (1024 * 1024)
        print(f"  Model:     READY ({model_path}, {size_mb:.1f} MB)")
    else:
        print(f"  Model:     NOT CACHED (will auto-download on first hand preset -> {model_path})")

    try:
        svg_res = importlib.resources.files("midicam.assets").joinpath("oldschoolbox-paper-pad-a4.svg")
        print(f"  PaperSVG:  READY ({svg_res.name})")
    except Exception as exc:
        print(f"  PaperSVG:  ERROR ({exc})")
        ok = False

    try:
        probe_midi = CoreMidiAdapter(f"{port_name} Doctor", alpha=1.0)
        probe_midi.close()
        ins, outs = list_midi_ports()
        print(f"  CoreMIDI:  OK (virtual port verified; {len(ins)} inputs, {len(outs)} outputs)")
    except Exception as exc:
        print(f"  CoreMIDI:  ERROR ({exc})")
        ok = False

    cams = list_macos_cameras()
    if cams:
        print(f"  Cameras:   {len(cams)} detected via macOS system_profiler:")
        for idx, cam in enumerate(cams):
            print(f"    [{idx}] {cam['name']}")
    else:
        print("  Cameras:   (no metadata from system_profiler; use --camera 0 or --camera 1)")

    print(f"  Status:    {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="midicam",
        description="MidiCam: Low-latency macOS webcam-to-CoreMIDI controller (native for OldSchoolBox MKII).",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--camera", default="auto", help="Webcam index or 'auto' (prefers external cam 1, falls back to 0)")
    p.add_argument("--port", default="OldSchoolBox Webcam", help="Virtual CoreMIDI port name")
    p.add_argument("--preset", choices=list(PRESET_ORDER) + ["paper"], default="paper1", help="Starting preset")
    p.add_argument("--smooth", type=float, default=0.25, help="EMA smoothing 0.05..1.0")
    p.add_argument("--width", type=int, default=960, help="Capture width")
    p.add_argument("--height", type=int, default=540, help="Capture height")
    p.add_argument("--flip-hands", action="store_true", help="Swap Left/Right hand assignments")
    p.add_argument("--model", type=Path, default=None, help="Path to hand_landmarker.task (auto-cached if omitted)")
    p.add_argument("--self-test", action="store_true", help="Run headless verification and exit")
    p.add_argument("--doctor", action="store_true", help="Check macOS environment, CoreMIDI, cameras, and assets")
    p.add_argument("--list-cameras", action="store_true", help="List detected macOS cameras and exit")
    p.add_argument("--list-midi", action="store_true", help="List available CoreMIDI ports and exit")
    p.add_argument("--list-presets", action="store_true", help="List available controller presets and exit")
    p.add_argument(
        "--export-pad",
        nargs="?",
        const="oldschoolbox-paper-pad-a4.svg",
        metavar="DEST",
        help="Export printable A4 ArUco Paper Pad SVG to DEST (default: ./oldschoolbox-paper-pad-a4.svg)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_presets:
        for key in PRESET_ORDER:
            print(f"  {key:<10} {PRESET_TITLES[key]}")
        return 0
    if args.list_cameras:
        from midicam.adapters.camera_avf import list_macos_cameras

        cams = list_macos_cameras()
        if not cams:
            print("No camera metadata reported by macOS system_profiler.")
            return 0
        for idx, cam in enumerate(cams):
            print(f"  [{idx}] {cam['name']}")
        return 0
    if args.list_midi:
        from midicam.adapters.midi_coremidi import list_midi_ports

        ins, outs = list_midi_ports()
        print("MIDI Inputs:")
        for p_name in ins or ["(none)"]:
            print(f"  - {p_name}")
        print("MIDI Outputs:")
        for p_name in outs or ["(none)"]:
            print(f"  - {p_name}")
        return 0
    if args.export_pad is not None:
        out_path = export_paper_pad(Path(args.export_pad).expanduser())
        print(f"Exported A4 Paper Pad SVG to {out_path}")
        return 0

    model_path = _resolve_model_path(args.model)
    if args.doctor:
        return run_doctor(model_path, args.port)
    if args.self_test:
        return run_self_test(model_path, args.port)

    if args.width <= 0 or args.height <= 0:
        print(f"ERROR: Invalid capture dimensions {args.width}x{args.height}; must be positive.", file=sys.stderr)
        return 2

    import cv2

    from midicam.adapters.camera_avf import AvFoundationCamera
    from midicam.adapters.midi_coremidi import CoreMidiAdapter
    from midicam.adapters.ui_opencv import WINDOW_NAME, ControlDock, draw_hand_hud, draw_hand_overlay
    from midicam.adapters.vision_aruco import ArucoPaperAdapter
    from midicam.adapters.vision_mediapipe import MediaPipeHandAdapter
    from midicam.domain.dj_engine import DjControllerEngine
    from midicam.domain.paper_engine import PaperMidiRouter

    try:
        midi_out = CoreMidiAdapter(args.port, alpha=args.smooth)
    except Exception as exc:
        print(f"ERROR: Could not open virtual CoreMIDI port '{args.port}': {exc}", file=sys.stderr)
        return 1

    start_preset = "paper1" if args.preset == "paper" else args.preset
    dj_engine = DjControllerEngine(midi_out, preset=start_preset)
    paper_cfg = PaperConfig()
    paper_adapter = ArucoPaperAdapter(paper_cfg)
    paper_router = PaperMidiRouter(midi_out)
    hand_adapter = MediaPipeHandAdapter(model_path)  # Lazy-loaded only if hand preset is used!

    try:
        camera = AvFoundationCamera(args.camera, args.width, args.height)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        midi_out.close()
        return 2

    if not camera.is_opened():
        print(
            f"ERROR: Could not open camera '{args.camera}'.\n"
            "On macOS: enable Camera access for your Terminal/IDE in\n"
            "  System Settings -> Privacy & Security -> Camera",
            file=sys.stderr,
        )
        midi_out.close()
        return 1

    print(f"MidiCam v{__version__} running (Camera {camera.cam_idx}) -> CoreMIDI '{args.port}' (preset={dj_engine.preset})")

    dock = ControlDock(paper_cfg, midi_out)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW_NAME, dock.on_mouse)

    stop_requested = False

    def _handle_sigterm(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    paused = False
    flip_hands = args.flip_hands
    t_start = time.monotonic()
    last_frame_t = t_start
    fps = 0.0
    flash_text = ""
    flash_until = 0.0
    rendered_first_frame = False

    def flash(msg: str, dur: float = 1.2) -> None:
        nonlocal flash_text, flash_until
        if msg:
            flash_text = msg
            flash_until = time.monotonic() + dur

    def switch_preset(target: str) -> None:
        if dj_engine.preset == "paper1" and target != "paper1":
            paper_router.reset()
        dj_engine.set_preset(target)
        flash(f"PRESET -> {PRESET_TITLES[target]}")

    try:
        consecutive_failures = 0
        while not stop_requested:
            ok, frame = camera.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 15:
                    print("ERROR: Camera stream lost after 15 consecutive failed reads.", file=sys.stderr)
                    break
                time.sleep(0.02)
                continue
            consecutive_failures = 0

            now = time.monotonic()
            dt = max(now - last_frame_t, 1e-4)
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt
            last_frame_t = now

            if dj_engine.preset == "paper1":
                view, fired, momentary, chaos_xy, p_status = paper_adapter.process_frame(frame, now)
                r_flash = paper_router.route(fired, momentary, chaos_xy, paper_cfg.trigger_mode, paused)
                if r_flash:
                    flash(r_flash)

                vh, vw = view.shape[:2]
                cv2.rectangle(view, (0, 0), (vw, 36), (14, 16, 20), -1)
                cv2.rectangle(view, (0, vh - 26), (vw, vh), (14, 16, 20), -1)
                cv2.putText(
                    view, f"PAPER 1 (Cam {camera.cam_idx}) | {p_status} | {fps:4.1f} FPS | {midi_out.last_tx}",
                    (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (80, 255, 160), 1, cv2.LINE_AA,
                )
                if now < flash_until:
                    cv2.putText(view, flash_text, (12, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (80, 240, 255), 2, cv2.LINE_AA)
                cv2.putText(
                    view, "Keys: [T] Trig/Mute [K] CLAHE [B] BG [C] Lock [V] Cam [1-7] Preset [SPACE] Play [Q] Quit",
                    (12, vh - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (170, 180, 190), 1, cv2.LINE_AA,
                )
                display_frame = dock.append_dock(view, camera.cam_idx)
            else:
                mirrored = cv2.flip(frame, 1)
                ts_ms = int((now - t_start) * 1000) + 1
                hands_feats, hands_lms = hand_adapter.detect(mirrored, ts_ms, flip_hands=flip_hands)
                statuses, eng_flash = dj_engine.step(hands_feats, now, paused)
                if eng_flash:
                    flash(eng_flash)
                for label, lm_list in hands_lms.items():
                    draw_hand_overlay(mirrored, lm_list, label, statuses.get(label, ""), hands_feats[label].is_fist)
                active_flash = flash_text if now < flash_until else ""
                draw_hand_hud(mirrored, args.port, dj_engine, paused, fps, midi_out, active_flash)
                display_frame = dock.append_dock(mirrored, camera.cam_idx)

            cv2.imshow(WINDOW_NAME, display_frame)
            rendered_first_frame = True

            action = dock.pending_action
            dock.pending_action = None
            key = cv2.waitKey(1) & 0xFF
            if rendered_first_frame and cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            if action == "mode":
                key = ord("t")
            elif action == "clahe":
                key = ord("k")
            elif action == "bg":
                key = ord("b")
            elif action == "lock":
                key = ord("c")
            elif action == "cam":
                key = ord("v")
            elif action == "snap":
                snap_path = Path.home() / "Desktop" / f"midicam-snap-{int(time.time())}.png"
                cv2.imwrite(str(snap_path), display_frame)
                flash(f"SAVED {snap_path.name}")

            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                midi_out.trigger_ch16_note(NOTE_PLAY)
                flash("PLAY / STOP (Ch16 N57)")
            elif key == ord("f"):
                midi_out.trigger_ch16_note(NOTE_FILL)
                flash("FILL 1-BAR (Ch16 N56)")
            elif key == ord("p"):
                paused = not paused
                flash("MIDI PAUSED" if paused else "MIDI RESUMED")
            elif key == ord("r"):
                paper_router.reset()
                midi_out.reset_neutral()
                flash("FX RESET TO NEUTRAL")
            elif key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5"), ord("6"), ord("7")):
                switch_preset(PRESET_ORDER[key - ord("1")])
            elif key == ord("l"):
                switch_preset("learn")
            elif key == ord("g"):
                flash(f"GRIDLOCK QNT -> {dj_engine.cycle_gridlock_div()}")
            elif key == ord("i"):
                iso = dj_engine.toggle_kick303_isolate()
                flash("ISOLATE KICK + 303: ON" if iso else "ISOLATE KICK + 303: ALL ON")
            elif key == ord("x"):
                flip_hands = not flip_hands
                flash(f"SWAP L/R HANDS: {'ON' if flip_hands else 'OFF'}")
            elif key == ord("t"):
                flash(f"PAPER MODE -> {paper_adapter.toggle_mode().upper()}")
            elif key == ord("k"):
                on = paper_adapter.toggle_clahe()
                flash(f"ARUCO CLAHE -> {'ON' if on else 'OFF'}")
            elif key == ord("b"):
                paper_adapter.reset_background()
                flash("PAPER BG RE-CALIBRATED")
            elif key == ord("c"):
                paper_adapter.reset_calibration()
                flash("ARUCO RE-LOCKING...")
            elif key in (ord("+"), ord("=")):
                paper_cfg.threshold = max(10.0, paper_cfg.threshold - 2.0)
                flash(f"THRESH -> {paper_cfg.threshold:.0f}")
            elif key == ord("-"):
                paper_cfg.threshold = min(75.0, paper_cfg.threshold + 2.0)
                flash(f"THRESH -> {paper_cfg.threshold:.0f}")
            elif key == ord("v"):
                if camera.cycle():
                    paper_adapter.reset_calibration()
                    flash(f"CAMERA -> {camera.cam_idx}")
                else:
                    flash("NO OTHER CAMERA")
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        paper_router.reset()
        midi_out.reset_neutral()
        camera.close()
        cv2.destroyAllWindows()
        midi_out.close()
        hand_adapter.close()

    return 0
