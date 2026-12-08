"""Pure domain DJ controller engine (hand presets, Spring-Back, Freeze, Gridlock)."""

from __future__ import annotations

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
    CHANNEL_NAMES,
    GRIDLOCK_DIVS,
    NOTE_FILL,
    NOTE_MUTE_ACID,
    NOTE_MUTE_BASS,
    NOTE_MUTE_KICK,
    NOTE_MUTE_SNARE,
    NOTE_SCENE_BASE,
    NOTE_SOLO_KICK,
    PRESET_TITLES,
    HandFeatures,
)
from midicam.domain.ports import MidiOutputPort

_ARRANGE_MUTE_MAP = {
    1: ("mute_kick",  NOTE_MUTE_KICK,  "MUTE KICK"),
    2: ("mute_snare", NOTE_MUTE_SNARE, "MUTE SNARE"),
    3: ("mute_bass",  NOTE_MUTE_BASS,  "MUTE BASS"),
    4: ("mute_acid",  NOTE_MUTE_ACID,  "MUTE ACID"),
}


def apply_center_deadzone(x: float, half_width: float = 0.07) -> float:
    """Bipolar deadzone snapping [0.5 - hw .. 0.5 + hw] to exact 0.5 (MIDI 64)."""
    x = max(0.0, min(1.0, x))
    if abs(x - 0.5) <= half_width:
        return 0.5
    if x < 0.5:
        return 0.5 * (x / (0.5 - half_width))
    return 0.5 + 0.5 * ((x - (0.5 + half_width)) / (0.5 - half_width))


class GestureHold:
    """Debounces discrete finger/pose gestures before triggering Ch16 actions."""

    def __init__(self, hold_sec: float = 0.35, cooldown_sec: float = 0.90) -> None:
        self.hold_sec = hold_sec
        self.cooldown_sec = cooldown_sec
        self._key: str | None = None
        self._since: float = 0.0
        self._last_fired: float = -10.0

    def update(self, key: str | None, now: float) -> str | None:
        if key is None:
            self._key = None
            return None
        if key != self._key:
            self._key = key
            self._since = now
            return None
        if (now - self._since) >= self.hold_sec and (now - self._last_fired) >= self.cooldown_sec:
            self._last_fired = now
            self._key = None
            return key
        return None


class DjControllerEngine:
    """Pure state machine for air-hand DJ presets, independent of OpenCV/MediaPipe."""

    def __init__(self, midi_out: MidiOutputPort, preset: str = "paper1") -> None:
        self.midi = midi_out
        self.preset = preset if preset in PRESET_TITLES else "paper1"
        self.left_hold = GestureHold(hold_sec=0.35, cooldown_sec=0.90)
        self.right_hold = GestureHold(hold_sec=0.35, cooldown_sec=0.90)
        self.buildup_engaged = False
        self.kill_low_active = False
        self.gridlock_div_idx = 0
        self.gridlock_mask = 0
        self.kick303_isolated = False

    def cycle_gridlock_div(self) -> str:
        self.gridlock_div_idx = (self.gridlock_div_idx + 1) % len(GRIDLOCK_DIVS)
        code, name = GRIDLOCK_DIVS[self.gridlock_div_idx]
        self.midi.set_gridlock_div(code)
        return name

    def gridlock_div_name(self) -> str:
        return GRIDLOCK_DIVS[self.gridlock_div_idx][1]

    def toggle_kick303_isolate(self) -> bool:
        self.kick303_isolated = not self.kick303_isolated
        mask = 0b01111110 if self.kick303_isolated else 0
        self.gridlock_mask = mask
        self.midi.send_gridlock_mask(mask, force=True)
        return self.kick303_isolated

    def set_preset(self, preset: str) -> None:
        if preset in PRESET_TITLES and preset != self.preset:
            if self.buildup_engaged or self.kill_low_active:
                self.midi.reset_neutral()
            self.buildup_engaged = False
            self.kill_low_active = False
            self.preset = preset
            if preset == "gridlock":
                code, _ = GRIDLOCK_DIVS[self.gridlock_div_idx]
                self.midi.set_gridlock_div(code)

    def step(
        self,
        hands: dict[str, HandFeatures],
        now: float,
        paused: bool,
    ) -> tuple[dict[str, str], str]:
        statuses: dict[str, str] = {}
        flash_msg = ""

        if paused:
            if self.buildup_engaged or self.kill_low_active:
                self.midi.reset_neutral()
                self.buildup_engaged = False
                self.kill_low_active = False
            return {side: "PAUSED" for side in hands}, ""

        right = hands.get("Right")
        left = hands.get("Left")

        if self.preset == "buildup":
            if right is not None and not right.is_fist:
                self.midi.send_cc(CC_DJ_FILTER, 0.5 + 0.5 * right.y)
                self.midi.send_cc(CC_REVERB_MIX, 0.75 * right.y)
                self.midi.send_cc(CC_DELAY_MIX, 0.68 * right.y)
                self.midi.send_cc(CC_DELAY_FB, 0.25 + 0.65 * right.x)
                self.midi.force_cc(CC_DUB_THROW, 127 if right.is_pinched else 0)
                self.buildup_engaged = True
                statuses["Right"] = "DUB THROW" if right.is_pinched else "WASH BUILD"
            else:
                if self.buildup_engaged:
                    self.midi.force_cc(CC_DJ_FILTER, 64)
                    self.midi.force_cc(CC_REVERB_MIX, 0)
                    self.midi.force_cc(CC_DELAY_MIX, 0)
                    self.midi.force_cc(CC_DUB_THROW, 0)
                    self.buildup_engaged = False
                    flash_msg = "DROP! (SNAP-BACK)"
                if right is not None:
                    statuses["Right"] = "DROP / LOCK"

            left_key: str | None = None
            if left is not None:
                if left.is_fist:
                    if not self.kill_low_active:
                        self.midi.force_cc(CC_ISO_KILL_LOW, 127)
                        self.kill_low_active = True
                    statuses["Left"] = "KILL LOW"
                else:
                    if self.kill_low_active:
                        self.midi.force_cc(CC_ISO_KILL_LOW, 0)
                        self.kill_low_active = False
                    if left.fingers == 5 and left.y > 0.78:
                        left_key = "fill"
                        statuses["Left"] = "HOLD -> FILL"
                    elif 1 <= left.fingers <= 4:
                        left_key = f"scene_{left.fingers}"
                        statuses["Left"] = f"{left.fingers}F -> SCENE {'ABCD'[left.fingers - 1]}"
                    else:
                        statuses["Left"] = f"{left.fingers}F"
            elif self.kill_low_active:
                self.midi.force_cc(CC_ISO_KILL_LOW, 0)
                self.kill_low_active = False

            fired = self.left_hold.update(left_key, now)
            if fired == "fill":
                self.midi.trigger_ch16_note(NOTE_FILL)
                flash_msg = "FILL 1-BAR (Ch16 N56)"
            elif fired and fired.startswith("scene_"):
                idx = int(fired[-1]) - 1
                self.midi.trigger_ch16_note(NOTE_SCENE_BASE + idx)
                flash_msg = f"QUEUE SCENE {'ABCD'[idx]} (Ch16 N{NOTE_SCENE_BASE + idx})"

        elif self.preset == "acid303":
            if right is not None:
                if right.is_fist:
                    statuses["Right"] = "FREEZE"
                else:
                    self.midi.send_cc(CC_BASS2_CUTOFF, right.x)
                    self.midi.send_cc(CC_BASS2_RESO, right.y)
                    self.midi.send_cc(CC_BASS2_ENVMOD, right.pinch)
                    statuses["Right"] = "ACID 303"
            if left is not None:
                if left.is_fist:
                    statuses["Left"] = "FREEZE"
                else:
                    self.midi.send_cc(CC_BASS1_CUTOFF, left.x)
                    self.midi.send_cc(CC_BASS1_RESO, left.y)
                    self.midi.send_cc(CC_BASS1_DECAY, left.pinch)
                    statuses["Left"] = "BASS 303"

        elif self.preset == "tekno":
            if right is not None:
                if right.is_fist:
                    statuses["Right"] = "FREEZE"
                else:
                    filt = apply_center_deadzone(right.x, half_width=0.07)
                    self.midi.send_cc(CC_DJ_FILTER, filt)
                    self.midi.send_cc(CC_MASTER_DRIVE, right.y)
                    self.midi.send_cc(CC_DELAY_MIX, right.pinch * 0.75)
                    self.midi.send_cc(CC_DELAY_FB, 0.25 + right.pinch * 0.60)
                    statuses["Right"] = "BYPASS" if filt == 0.5 else "MASTER FX"

            left_key = None
            if left is not None:
                if left.is_fist:
                    left_key = "fill"
                    statuses["Left"] = "HOLD -> FILL"
                else:
                    self.midi.send_cc(CC_KICK_DRIVE, left.x)
                    self.midi.send_cc(CC_KICK_RUMBLE, left.y)
                    self.midi.send_cc(CC_KICK_DECAY, left.pinch)
                    statuses["Left"] = "KICK SCULPT"
            if self.left_hold.update(left_key, now) == "fill":
                self.midi.trigger_ch16_note(NOTE_FILL)
                flash_msg = "FILL 1-BAR (Ch16 N56)"

        elif self.preset == "arrange":
            left_key = None
            if left is not None:
                if left.is_fist:
                    left_key = "fill"
                    statuses["Left"] = "HOLD -> FILL"
                elif 1 <= left.fingers <= 4:
                    left_key = f"scene_{left.fingers}"
                    statuses["Left"] = f"{left.fingers}F -> SCENE {'ABCD'[left.fingers - 1]}"
                else:
                    statuses["Left"] = f"{left.fingers}F"
            lf = self.left_hold.update(left_key, now)
            if lf == "fill":
                self.midi.trigger_ch16_note(NOTE_FILL)
                flash_msg = "FILL 1-BAR (Ch16 N56)"
            elif lf and lf.startswith("scene_"):
                idx = int(lf[-1]) - 1
                self.midi.trigger_ch16_note(NOTE_SCENE_BASE + idx)
                flash_msg = f"QUEUE SCENE {'ABCD'[idx]} (Ch16 N{NOTE_SCENE_BASE + idx})"

            right_key = None
            if right is not None:
                if right.fingers in _ARRANGE_MUTE_MAP:
                    right_key = _ARRANGE_MUTE_MAP[right.fingers][0]
                    statuses["Right"] = f"{right.fingers}F -> {_ARRANGE_MUTE_MAP[right.fingers][2]}"
                elif right.fingers == 5 and right.y > 0.75:
                    right_key = "solo_kick"
                    statuses["Right"] = "5F -> KICK SOLO"
                else:
                    statuses["Right"] = "IDLE"
            rf = self.right_hold.update(right_key, now)
            if rf == "solo_kick":
                self.midi.trigger_ch16_note(NOTE_SOLO_KICK)
                flash_msg = "KICK SOLO TOGGLE (Ch16 N44)"
            elif rf:
                for _, (k, note, label) in _ARRANGE_MUTE_MAP.items():
                    if rf == k:
                        self.midi.trigger_ch16_note(note)
                        flash_msg = f"{label} (Ch16 N{note})"

        elif self.preset == "gridlock":
            mask = self.gridlock_mask
            if left is not None:
                lo = 0
                active_names = []
                for i in range(4):
                    if left.finger_bits[i]:
                        active_names.append(CHANNEL_NAMES[i][:2])
                    else:
                        lo |= 1 << i
                mask = (mask & 0xF0) | lo
                statuses["Left"] = " ".join(active_names) if active_names else "ALL MUTE"
            if right is not None:
                hi = 0
                active_names = []
                for i in range(4):
                    if right.finger_bits[i]:
                        active_names.append(CHANNEL_NAMES[4 + i][:2])
                    else:
                        hi |= 1 << i
                mask = (mask & 0x0F) | (hi << 4)
                statuses["Right"] = " ".join(active_names) if active_names else "ALL MUTE"
            if mask != self.gridlock_mask:
                self.gridlock_mask = mask
                self.midi.send_gridlock_mask(mask)

        elif self.preset == "kick303":
            if left is not None:
                if left.is_fist:
                    if not self.kill_low_active:
                        self.midi.force_cc(CC_ISO_KILL_LOW, 127)
                        self.kill_low_active = True
                    statuses["Left"] = "KILL KICK/LOW"
                else:
                    if self.kill_low_active:
                        self.midi.force_cc(CC_ISO_KILL_LOW, 0)
                        self.kill_low_active = False
                    self.midi.send_cc(CC_KICK_DRIVE, left.x)
                    self.midi.send_cc(CC_KICK_TUNE, left.y)
                    self.midi.send_cc(CC_KICK_RUMBLE, left.pinch)
                    statuses["Left"] = "KICK LIVE"
            elif self.kill_low_active:
                self.midi.force_cc(CC_ISO_KILL_LOW, 0)
                self.kill_low_active = False

            if right is not None:
                if right.is_fist:
                    statuses["Right"] = "303 FREEZE"
                else:
                    self.midi.send_cc(CC_BASS2_CUTOFF, right.x)
                    self.midi.send_cc(CC_BASS2_RESO, right.y)
                    self.midi.send_cc(CC_BASS2_ENVMOD, right.pinch)
                    statuses["Right"] = "303 ACID"

        elif self.preset == "learn":
            if right is not None:
                if right.is_fist:
                    statuses["Right"] = "FREEZE"
                else:
                    self.midi.send_cc(20, right.x)
                    self.midi.send_cc(21, right.y)
                    statuses["Right"] = "CC20/21"
            if left is not None:
                if left.is_fist:
                    statuses["Left"] = "FREEZE"
                else:
                    self.midi.send_cc(22, left.x)
                    self.midi.send_cc(23, left.y)
                    statuses["Left"] = "CC22/23"

        return statuses, flash_msg
