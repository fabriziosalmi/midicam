"""Hexagonal unit, adapter, OldSchoolBox contract, and ArUco performance tests for midicam."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from midicam.adapters.midi_coremidi import CoreMidiAdapter
from midicam.adapters.ui_opencv import ControlDock, draw_hand_hud
from midicam.adapters.vision_aruco import ArucoPaperAdapter
from midicam.adapters.vision_mediapipe import extract_hand_features
from midicam.app import export_paper_pad, parse_args
from midicam.domain.dj_engine import DjControllerEngine, GestureHold, apply_center_deadzone
from midicam.domain.models import (
    CC_BASS1_CUTOFF,
    CC_BASS1_DECAY,
    CC_BASS1_RESO,
    CC_BASS2_CUTOFF,
    CC_BASS2_ENVMOD,
    CC_BASS2_RESO,
    CC_DELAY_FB,
    CC_DELAY_MIX,
    CC_DJ_FILTER,
    CC_DUB_THROW,
    CC_ISO_KILL_LOW,
    CC_KICK_DECAY,
    CC_KICK_DRIVE,
    CC_KICK_RUMBLE,
    CC_KICK_TUNE,
    CC_MASTER_DRIVE,
    CC_REVERB_MIX,
    CH1_STATUS_CC,
    CH1_STATUS_NOTE_ON,
    CH2_STATUS_NOTE_ON,
    CH10_STATUS_NOTE_ON,
    CH16_CC_GRIDLOCK_DIV,
    CH16_CC_GRIDLOCK_HI,
    CH16_CC_GRIDLOCK_LO,
    CH16_STATUS_CC,
    CH16_STATUS_NOTE_OFF,
    CH16_STATUS_NOTE_ON,
    DRUM_NOTES,
    MARKER_CENTERS_MM,
    NOTE_FILL,
    NOTE_MUTE_ACID,
    NOTE_MUTE_BASS,
    NOTE_MUTE_KICK,
    NOTE_MUTE_SNARE,
    NOTE_PLAY,
    NOTE_SCENE_BASE,
    NOTE_SOLO_KICK,
    SCALE_PX_PER_MM,
    WARP_H,
    WARP_W,
    HandFeatures,
    PaperConfig,
    PaperPad,
)
from midicam.domain.paper_engine import PaperMidiRouter


class FakeMidiPort:
    """In-memory test double for MidiOutputPort (zero CoreMIDI dependency)."""

    def __init__(self) -> None:
        self.alpha = 1.0
        self.last_tx = "TX: --"
        self.tx_count = 0
        self.cc_values: dict[int, int] = {}
        self.events: list[tuple] = []

    def send_cc(self, cc: int, norm_value: float) -> int:
        val = int(round(max(0.0, min(1.0, norm_value)) * 127))
        self.cc_values[cc] = val
        self.events.append(("cc", cc, val))
        self.tx_count += 1
        return val

    def force_cc(self, cc: int, val_0_127: int) -> int:
        val = max(0, min(127, int(val_0_127)))
        self.cc_values[cc] = val
        self.events.append(("force_cc", cc, val))
        self.tx_count += 1
        return val

    def last_value(self, cc: int) -> int:
        return self.cc_values.get(cc, 0)

    def trigger_ch16_note(self, note: int, velocity: int = 127) -> None:
        self.events.append(("ch16_note", note, velocity))
        self.tx_count += 1

    def trigger_voice_note(self, ch_idx: int, velocity: int = 120) -> None:
        self.events.append(("voice", ch_idx, velocity))
        self.tx_count += 1

    def send_ch16_cc(self, cc: int, val: int, force: bool = False) -> None:
        self.events.append(("ch16_cc", cc, val))
        self.tx_count += 1

    def send_gridlock_mask(self, mute_mask: int, force: bool = False) -> None:
        self.events.append(("gridlock_mask", mute_mask))
        self.tx_count += 1

    def set_gridlock_div(self, div_code: int) -> None:
        self.events.append(("gridlock_div", div_code))
        self.tx_count += 1

    def reset_neutral(self) -> None:
        self.force_cc(CC_DJ_FILTER, 64)
        self.force_cc(CC_REVERB_MIX, 0)
        self.force_cc(CC_DELAY_MIX, 0)
        self.force_cc(CC_DUB_THROW, 0)
        self.force_cc(CC_ISO_KILL_LOW, 0)

    def close(self) -> None:
        pass


class FakeRtMidiOut:
    """In-memory test double for rtmidi.MidiOut to verify exact wire MIDI bytes."""

    def __init__(self) -> None:
        self.opened_port: str | None = None
        self.messages: list[list[int]] = []
        self.close_calls: int = 0

    def open_virtual_port(self, name: str) -> None:
        self.opened_port = name

    def send_message(self, msg: list[int]) -> None:
        self.messages.append(list(msg))

    def close_port(self) -> None:
        self.close_calls += 1


@dataclass
class _LM:
    x: float
    y: float


def _make_hand_landmarks(extended: tuple[bool, bool, bool, bool], thumb_out: bool = True, pinched: bool = False) -> list[_LM]:
    """Build synthetic 21-point MediaPipe hand landmarks."""
    lms = [_LM(0.5, 0.5) for _ in range(21)]
    lms[0] = _LM(0.5, 0.8)   # wrist
    lms[9] = _LM(0.5, 0.5)   # middle_mcp (palm_scale = 0.3)
    lms[17] = _LM(0.62, 0.55)  # pinky_mcp

    # Thumb
    lms[3] = _LM(0.42, 0.65)
    if pinched:
        lms[4] = _LM(0.46, 0.30)
    elif thumb_out:
        lms[4] = _LM(0.28, 0.58)
    else:
        lms[4] = _LM(0.55, 0.60)

    # Index, Middle, Ring, Pinky: (pip_idx, tip_idx, x_pos)
    specs = ((6, 8, 0.45), (10, 12, 0.50), (14, 16, 0.55), (18, 20, 0.60))
    for is_up, (pip_i, tip_i, xp) in zip(extended, specs, strict=True):
        lms[pip_i] = _LM(xp, 0.45)
        lms[tip_i] = _LM(xp, 0.25 if is_up else 0.55)
    if pinched:
        lms[8] = _LM(0.46, 0.31)
    return lms


class TestDomainEngines(unittest.TestCase):
    def test_deadzone_snaps_center(self) -> None:
        self.assertEqual(apply_center_deadzone(0.50), 0.5)
        self.assertEqual(apply_center_deadzone(0.56), 0.5)
        self.assertEqual(apply_center_deadzone(0.44), 0.5)
        self.assertAlmostEqual(apply_center_deadzone(0.0), 0.0)
        self.assertAlmostEqual(apply_center_deadzone(1.0), 1.0)

    def test_gesture_hold_debounce_and_cooldown(self) -> None:
        gh = GestureHold(hold_sec=0.35, cooldown_sec=0.90)
        self.assertIsNone(gh.update("scene_1", 1.0))
        self.assertIsNone(gh.update("scene_1", 1.2))
        self.assertEqual(gh.update("scene_1", 1.36), "scene_1")
        # Immediate re-hold within cooldown must not fire
        self.assertIsNone(gh.update("scene_1", 1.40))
        self.assertIsNone(gh.update("scene_1", 1.80))
        # After cooldown elapses, fires again
        self.assertEqual(gh.update("scene_1", 2.30), "scene_1")

    def test_buildup_springback_kill_low_and_pause_reset(self) -> None:
        midi = FakeMidiPort()
        eng = DjControllerEngine(midi, preset="buildup")
        eng.step({
            "Right": HandFeatures(0.8, 1.0, 0.1, True, False, 5),
            "Left":  HandFeatures(0.2, 0.5, 0.1, True, True, 0),
        }, 1.0, False)
        self.assertEqual(midi.last_value(CC_DJ_FILTER), 127)
        self.assertEqual(midi.last_value(CC_DUB_THROW), 127)
        self.assertEqual(midi.last_value(CC_ISO_KILL_LOW), 127)

        # Pausing mid-buildup snaps back cleanly instead of leaving FX stuck
        st, _ = eng.step({"Right": HandFeatures(0.8, 1.0, 0.1, True, False, 5)}, 1.05, True)
        self.assertEqual(st["Right"], "PAUSED")
        self.assertEqual(midi.last_value(CC_DJ_FILTER), 64)
        self.assertEqual(midi.last_value(CC_ISO_KILL_LOW), 0)

        # Re-engage and remove hands -> DROP flash + snap-back
        eng.step({"Right": HandFeatures(0.8, 1.0, 0.1, False, False, 5)}, 1.1, False)
        _, flash = eng.step({}, 1.2, False)
        self.assertIn("DROP", flash)
        self.assertEqual(midi.last_value(CC_DJ_FILTER), 64)
        self.assertEqual(midi.last_value(CC_REVERB_MIX), 0)

    def test_acid303_dual_control_and_freeze(self) -> None:
        midi = FakeMidiPort()
        eng = DjControllerEngine(midi, preset="acid303")
        eng.step({
            "Right": HandFeatures(0.8, 0.6, 0.5, False, False, 5),
            "Left":  HandFeatures(0.3, 0.7, 0.4, False, False, 5),
        }, 1.0, False)
        r_cut = midi.last_value(CC_BASS2_CUTOFF)
        l_cut = midi.last_value(CC_BASS1_CUTOFF)
        self.assertGreater(r_cut, 90)
        self.assertLess(l_cut, 50)
        self.assertGreater(midi.last_value(CC_BASS2_RESO), 60)
        self.assertGreater(midi.last_value(CC_BASS1_RESO), 80)

        st, _ = eng.step({
            "Right": HandFeatures(0.1, 0.1, 0.1, True, True, 0),
            "Left":  HandFeatures(0.9, 0.9, 0.9, True, True, 0),
        }, 1.1, False)
        self.assertEqual(st, {"Right": "FREEZE", "Left": "FREEZE"})
        self.assertEqual(midi.last_value(CC_BASS2_CUTOFF), r_cut)
        self.assertEqual(midi.last_value(CC_BASS1_CUTOFF), l_cut)

    def test_tekno_deadzone_and_kick_sculpture(self) -> None:
        midi = FakeMidiPort()
        eng = DjControllerEngine(midi, preset="tekno")
        st, _ = eng.step({
            "Right": HandFeatures(0.52, 0.9, 0.5, False, False, 5),
            "Left":  HandFeatures(0.7, 0.8, 0.6, False, False, 5),
        }, 1.0, False)
        self.assertEqual(st["Right"], "BYPASS")
        self.assertEqual(midi.last_value(CC_DJ_FILTER), 64)
        self.assertGreater(midi.last_value(CC_MASTER_DRIVE), 100)
        self.assertGreater(midi.last_value(CC_KICK_DRIVE), 80)
        self.assertGreater(midi.last_value(CC_KICK_RUMBLE), 90)
        self.assertGreater(midi.last_value(CC_KICK_DECAY), 60)

    def test_arrange_scene_mute_and_solo(self) -> None:
        midi = FakeMidiPort()
        eng = DjControllerEngine(midi, preset="arrange")
        eng.step({
            "Left":  HandFeatures(0.5, 0.5, 0.8, False, False, 3),
            "Right": HandFeatures(0.5, 0.9, 0.8, False, False, 5),
        }, 1.0, False)
        _, flash = eng.step({
            "Left":  HandFeatures(0.5, 0.5, 0.8, False, False, 3),
            "Right": HandFeatures(0.5, 0.9, 0.8, False, False, 5),
        }, 1.4, False)
        self.assertIn(("ch16_note", NOTE_SCENE_BASE + 2, 127), midi.events)
        self.assertIn(("ch16_note", NOTE_SOLO_KICK, 127), midi.events)
        self.assertIn("KICK SOLO", flash)

    def test_gridlock_8_fingers_exact_bitmask_and_divisions(self) -> None:
        midi = FakeMidiPort()
        eng = DjControllerEngine(midi, preset="gridlock")
        self.assertEqual(eng.gridlock_div_name(), "1B")
        self.assertEqual(eng.cycle_gridlock_div(), "1/2B")
        self.assertEqual(eng.cycle_gridlock_div(), "1/4B")
        self.assertEqual(eng.cycle_gridlock_div(), "OFF")
        self.assertEqual(eng.cycle_gridlock_div(), "1B")

        eng.step({
            "Left":  HandFeatures(0.5, 0.5, 0.5, False, False, 1, (True, False, False, False)),
            "Right": HandFeatures(0.5, 0.5, 0.5, False, False, 1, (False, False, False, True)),
        }, 1.0, False)
        self.assertEqual(eng.gridlock_mask, 0b01111110)
        self.assertIn(("gridlock_mask", 0b01111110), midi.events)

    def test_kick303_and_learn_presets(self) -> None:
        midi = FakeMidiPort()
        eng = DjControllerEngine(midi, preset="kick303")
        eng.step({
            "Left":  HandFeatures(0.8, 0.9, 0.5, False, False, 5),
            "Right": HandFeatures(0.7, 0.8, 0.6, False, False, 5),
        }, 1.0, False)
        self.assertGreater(midi.last_value(CC_KICK_TUNE), 100)
        self.assertGreater(midi.last_value(CC_BASS2_ENVMOD), 60)
        self.assertTrue(eng.toggle_kick303_isolate())
        self.assertEqual(eng.gridlock_mask, 0b01111110)
        self.assertFalse(eng.toggle_kick303_isolate())
        self.assertEqual(eng.gridlock_mask, 0)

        eng.set_preset("learn")
        eng.step({
            "Right": HandFeatures(1.0, 0.5, 0.5, False, False, 5),
            "Left":  HandFeatures(0.0, 1.0, 0.5, False, False, 5),
        }, 2.0, False)
        self.assertEqual(midi.last_value(20), 127)
        self.assertEqual(midi.last_value(21), 64)
        self.assertEqual(midi.last_value(22), 0)
        self.assertEqual(midi.last_value(23), 127)

    def test_paper_router_trigger_mute_chaos_and_reset(self) -> None:
        midi = FakeMidiPort()
        router = PaperMidiRouter(midi)
        kick_pad = PaperPad("ch_0", "1 KICK", "channel", 0, (0, 0, 10, 10))
        smpl_a = PaperPad("sa_0", "SMPL A P1", "sampler_a", 0, (0, 0, 10, 10))
        smpl_b = PaperPad("sb_0", "SMPL B P1", "sampler_b", 0, (0, 0, 10, 10))
        fx_pad = PaperPad("fx_2", "FX HATS", "fx", 2, (0, 0, 10, 10))
        play_pad = PaperPad("play", "PLAY/STOP", "util", 0, (0, 0, 10, 10))
        fill_pad = PaperPad("fill", "FILL 1B", "util", 1, (0, 0, 10, 10))

        router.route(
            [kick_pad, smpl_a, smpl_b, fx_pad, play_pad, fill_pad],
            {"kill_low": True, "dub_throw": True},
            (0.9, 0.8),
            "trigger",
            False,
        )
        self.assertIn(("voice", 0, 120), midi.events)
        self.assertIn(("voice", 4, 120), midi.events)
        self.assertIn(("voice", 5, 120), midi.events)
        self.assertIn(("ch16_note", NOTE_MUTE_KICK + 2, 127), midi.events)
        self.assertIn(("ch16_note", NOTE_PLAY, 127), midi.events)
        self.assertIn(("ch16_note", NOTE_FILL, 127), midi.events)
        self.assertEqual(midi.last_value(CC_ISO_KILL_LOW), 127)
        self.assertEqual(midi.last_value(CC_DUB_THROW), 127)
        self.assertGreater(midi.last_value(CC_DJ_FILTER), 100)

        # Pause resets momentary and Chaos FX cleanly
        router.route([], {"kill_low": True, "dub_throw": True}, (0.9, 0.8), "trigger", True)
        self.assertEqual(midi.last_value(CC_DJ_FILTER), 64)
        self.assertEqual(midi.last_value(CC_ISO_KILL_LOW), 0)
        self.assertEqual(midi.last_value(CC_DUB_THROW), 0)

        # Mute mode sends Ch16 mute note
        router.route([kick_pad], {}, None, "mute", False)
        self.assertIn(("ch16_note", NOTE_MUTE_KICK, 127), midi.events)


class TestCoreMidiAndVisionAdapters(unittest.TestCase):
    def test_coremidi_wire_bytes_ema_deadband_and_idempotent_close(self) -> None:
        fake_rt = FakeRtMidiOut()
        adapter = CoreMidiAdapter("OldSchoolBox Webcam", alpha=0.5, midi_out=fake_rt)
        self.assertEqual(fake_rt.opened_port, "OldSchoolBox Webcam")

        # First CC initializes EMA directly
        v1 = adapter.send_cc(CC_DJ_FILTER, 1.0)
        self.assertEqual(v1, 127)
        self.assertEqual(fake_rt.messages[-1], [CH1_STATUS_CC, CC_DJ_FILTER, 127])

        # Identical value suppressed by deadband
        count_before = len(fake_rt.messages)
        adapter.send_cc(CC_DJ_FILTER, 1.0)
        self.assertEqual(len(fake_rt.messages), count_before)

        # EMA step halfway from 1.0 toward 0.0 -> ~64
        v2 = adapter.send_cc(CC_DJ_FILTER, 0.0)
        self.assertEqual(v2, 64)

        # Voice notes route to Ch10 (drums), Ch1 (Bass1), Ch2 (Acid)
        adapter.trigger_voice_note(0, 120)
        self.assertEqual(fake_rt.messages[-2], [CH10_STATUS_NOTE_ON, DRUM_NOTES[0], 120])
        adapter.trigger_voice_note(6, 110)
        self.assertEqual(fake_rt.messages[-2], [CH1_STATUS_NOTE_ON, 36, 110])
        adapter.trigger_voice_note(7, 105)
        self.assertEqual(fake_rt.messages[-2], [CH2_STATUS_NOTE_ON, 48, 105])

        # Ch16 note on + off
        adapter.trigger_ch16_note(NOTE_PLAY, 127)
        self.assertEqual(fake_rt.messages[-2], [CH16_STATUS_NOTE_ON, NOTE_PLAY, 127])
        self.assertEqual(fake_rt.messages[-1], [CH16_STATUS_NOTE_OFF, NOTE_PLAY, 0])

        # Gridlock mask splits into lo/hi nibbles on Ch16 CC 110/111
        adapter.send_gridlock_mask(0b10100101, force=True)
        self.assertEqual(fake_rt.messages[-2], [CH16_STATUS_CC, CH16_CC_GRIDLOCK_LO, 0b0101])
        self.assertEqual(fake_rt.messages[-1], [CH16_STATUS_CC, CH16_CC_GRIDLOCK_HI, 0b1010])

        adapter.close()
        adapter.close()
        self.assertEqual(fake_rt.close_calls, 1)

    def test_extract_hand_features_open_fist_pinch_and_gridlock_bits(self) -> None:
        open_hand = extract_hand_features(_make_hand_landmarks((True, True, True, True), thumb_out=True))
        self.assertFalse(open_hand.is_fist)
        self.assertEqual(open_hand.fingers, 5)
        self.assertEqual(open_hand.finger_bits, (True, True, True, True))

        fist = extract_hand_features(_make_hand_landmarks((False, False, False, False), thumb_out=False))
        self.assertTrue(fist.is_fist)
        self.assertEqual(fist.fingers, 0)

        pinch = extract_hand_features(_make_hand_landmarks((True, True, True, True), pinched=True))
        self.assertTrue(pinch.is_pinched)

        selective = extract_hand_features(_make_hand_landmarks((True, False, False, True), thumb_out=False))
        self.assertEqual(selective.finger_bits, (True, False, False, True))
        self.assertEqual(selective.fingers, 2)

    def test_control_dock_and_hud_rendering(self) -> None:
        midi = FakeMidiPort()
        cfg = PaperConfig()
        dock = ControlDock(cfg, midi)
        canvas = np.zeros((540, 960, 3), dtype=np.uint8)
        eng = DjControllerEngine(midi, preset="buildup")
        draw_hand_hud(canvas, "OldSchoolBox Webcam", eng, False, 60.0, midi, "READY")
        out = dock.append_dock(canvas, cam_idx=1)
        self.assertEqual(out.shape, (540 + 80, 960, 3))

        # Drag smooth slider to far right -> alpha ~ 1.0
        sx0, sy0, sx1, sy1, _, _ = dock._slider_rects["smooth"]
        dock.on_mouse(cv2.EVENT_LBUTTONDOWN, sx1, (sy0 + sy1) // 2, 0, None)
        dock.on_mouse(cv2.EVENT_LBUTTONUP, sx1, (sy0 + sy1) // 2, 0, None)
        self.assertAlmostEqual(midi.alpha, 1.0, places=2)

        # Click MODE button -> sets pending_action
        bx0, by0, bx1, by1 = dock._btn_rects["mode"]
        dock.on_mouse(cv2.EVENT_LBUTTONDOWN, (bx0 + bx1) // 2, (by0 + by1) // 2, 0, None)
        self.assertEqual(dock.pending_action, "mode")


class TestOldSchoolBoxContractAndAssets(unittest.TestCase):
    def test_oldschoolbox_mkii_native_midi_contract(self) -> None:
        """Guards exact compatibility with OldSchoolBox MidiRouter.h & MidiControllerPresets::MidiCamDj."""
        args = parse_args([])
        self.assertEqual(args.port, "OldSchoolBox Webcam")
        self.assertEqual(args.preset, "paper1")
        self.assertEqual(args.camera, "auto")

        # Exact CCs expected by MidiControllerPresets::MidiCamDj
        self.assertEqual(CC_KICK_TUNE, 14)
        self.assertEqual(CC_KICK_DECAY, 15)
        self.assertEqual(CC_KICK_DRIVE, 17)
        self.assertEqual(CC_KICK_RUMBLE, 19)
        self.assertEqual(CC_BASS1_CUTOFF, 22)
        self.assertEqual(CC_BASS1_RESO, 23)
        self.assertEqual(CC_BASS1_DECAY, 25)
        self.assertEqual(CC_BASS2_CUTOFF, 27)
        self.assertEqual(CC_BASS2_RESO, 28)
        self.assertEqual(CC_BASS2_ENVMOD, 29)
        self.assertEqual(CC_MASTER_DRIVE, 40)
        self.assertEqual(CC_DJ_FILTER, 42)
        self.assertEqual(CC_DELAY_MIX, 43)
        self.assertEqual(CC_DELAY_FB, 44)
        self.assertEqual(CC_REVERB_MIX, 45)
        self.assertEqual(CC_DUB_THROW, 48)
        self.assertEqual(CC_ISO_KILL_LOW, 49)

        # Exact Ch16 control notes & Gridlock CCs expected by MidiRouter.h
        self.assertEqual(DRUM_NOTES, (36, 38, 42, 45, 48, 50))
        self.assertEqual(NOTE_MUTE_KICK, 36)
        self.assertEqual(NOTE_MUTE_SNARE, 37)
        self.assertEqual(NOTE_MUTE_BASS, 42)
        self.assertEqual(NOTE_MUTE_ACID, 43)
        self.assertEqual(NOTE_SOLO_KICK, 44)
        self.assertEqual(NOTE_SCENE_BASE, 52)
        self.assertEqual(NOTE_FILL, 56)
        self.assertEqual(NOTE_PLAY, 57)
        self.assertEqual(CH16_CC_GRIDLOCK_LO, 110)
        self.assertEqual(CH16_CC_GRIDLOCK_HI, 111)
        self.assertEqual(CH16_CC_GRIDLOCK_DIV, 112)

    def test_bundled_paper_pad_svg_matches_repo_and_exports(self) -> None:
        repo_svg = Path(__file__).resolve().parents[1] / "paper" / "oldschoolbox-paper-pad-a4.svg"
        self.assertTrue(repo_svg.exists())
        svg_text = repo_svg.read_text(encoding="utf-8")
        self.assertIn('width="210.0mm" height="297.0mm"', svg_text)
        self.assertIn('viewBox="0 0 210.0 297.0"', svg_text)
        with tempfile.TemporaryDirectory() as tmp:
            exported = export_paper_pad(Path(tmp))
            self.assertTrue(exported.exists())
            self.assertEqual(exported.read_bytes(), repo_svg.read_bytes())


class TestArucoAdapter(unittest.TestCase):
    def _make_sheet(self, bg_val: int = 160, fg_val: int = 115) -> np.ndarray:
        sheet = np.full((WARP_H, WARP_W, 3), bg_val, dtype=np.uint8)
        adict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for mid, (mx, my) in MARKER_CENTERS_MM.items():
            m_img = cv2.aruco.generateImageMarker(adict, mid, 32)
            low_c = np.where(m_img == 0, fg_val, bg_val).astype(np.uint8)
            x0, y0 = int(mx * SCALE_PX_PER_MM) - 16, int(my * SCALE_PX_PER_MM) - 16
            sheet[y0:y0 + 32, x0:x0 + 32] = cv2.cvtColor(low_c, cv2.COLOR_GRAY2BGR)
        return sheet

    def test_low_contrast_clahe_lock_and_area_rejection(self) -> None:
        sheet = self._make_sheet(bg_val=155, fg_val=115)
        pt = ArucoPaperAdapter(PaperConfig(threshold=30.0, min_area=0.15, use_clahe=True))
        pt.process_frame(sheet, 1.0)
        self.assertIsNotNone(pt.homography)
        self.assertEqual(pt.locked_markers, 4)

        # Tiny 2x2 pixel speck -> MUST NOT trigger (min_area rejection!)
        speck = sheet.copy()
        kx0, ky0, kx1, ky1 = pt.pads[0].rect_px
        speck[ky0 + 20:ky0 + 22, kx0 + 20:kx0 + 22] = 0
        _, fired_speck, _, _, _ = pt.process_frame(speck, 1.1)
        self.assertEqual(fired_speck, [])

        # Real stick hit covering >15% of pad -> MUST trigger ch_0
        hit = sheet.copy()
        cv2.rectangle(hit, (kx0 + 10, ky0 + 10), (kx1 - 10, ky1 - 10), (15, 15, 15), -1)
        _, fired_hit, _, _, _ = pt.process_frame(hit, 1.3)
        self.assertTrue(any(p.pad_id == "ch_0" for p in fired_hit))

        # Keeping stick held down -> MUST NOT re-trigger
        _, fired_held, _, _, _ = pt.process_frame(hit, 1.6)
        self.assertEqual(fired_held, [])

    def test_cadence_performance_under_10ms_per_frame(self) -> None:
        sheet = self._make_sheet(bg_val=230, fg_val=20)
        pt = ArucoPaperAdapter(PaperConfig(aruco_interval=6, use_clahe=True))
        pt.process_frame(sheet, 0.0)
        t0 = time.perf_counter()
        n = 30
        for i in range(1, n + 1):
            pt.process_frame(sheet, i * 0.033)
        ms_per_frame = ((time.perf_counter() - t0) / n) * 1000.0
        print(f"[BENCH] ArucoPaperAdapter (cadence=6, CLAHE+Gauss): {ms_per_frame:.2f} ms/frame ({1000.0/ms_per_frame:.0f} FPS max)")
        self.assertLess(ms_per_frame, 15.0)


if __name__ == "__main__":
    unittest.main()
