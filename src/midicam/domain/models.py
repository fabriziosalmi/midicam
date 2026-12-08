"""Pure domain models, MIDI constants, and A4 Paper Pad v3 geometry."""

from __future__ import annotations

from dataclasses import dataclass

# MIDI status bytes (OldSchoolBox MidiRouter.h + MidiControllerPresets::MidiCamDj)
CH1_STATUS_CC = 0xB0
CH1_STATUS_NOTE_ON = 0x90
CH1_STATUS_NOTE_OFF = 0x80
CH2_STATUS_NOTE_ON = 0x91
CH2_STATUS_NOTE_OFF = 0x81
CH10_STATUS_NOTE_ON = 0x99
CH10_STATUS_NOTE_OFF = 0x89
CH16_STATUS_CC = 0xBF
CH16_STATUS_NOTE_ON = 0x9F
CH16_STATUS_NOTE_OFF = 0x8F

DRUM_NOTES = (36, 38, 42, 45, 48, 50)  # Kick, Snare, Hats, Tom, Perc1, Perc2

NOTE_MUTE_KICK = 36
NOTE_MUTE_SNARE = 37
NOTE_MUTE_BASS = 42
NOTE_MUTE_ACID = 43
NOTE_SOLO_KICK = 44
NOTE_SCENE_BASE = 52  # 52..55 -> Scene A..D
NOTE_FILL = 56
NOTE_PLAY = 57

# Channel 16 Gridlock CCs (MidiRouter.h)
CH16_CC_GRIDLOCK_LO = 110
CH16_CC_GRIDLOCK_HI = 111
CH16_CC_GRIDLOCK_DIV = 112  # 0=OFF, 1=1/4B, 2=1B, 3=1/2B

GRIDLOCK_DIVS = ((2, "1B"), (3, "1/2B"), (1, "1/4B"), (0, "OFF"))
CHANNEL_NAMES = ("KICK", "SNARE", "HATS", "TOM", "PERC1", "PERC2", "BASS", "ACID")

# MidiCam DJ CC numbers (strict superset of Standard / Generic 16-Knob)
CC_KICK_TUNE = 14
CC_KICK_DECAY = 15
CC_KICK_DRIVE = 17
CC_KICK_RUMBLE = 19
CC_BASS1_CUTOFF = 22
CC_BASS1_RESO = 23
CC_BASS1_DECAY = 25
CC_BASS2_CUTOFF = 27
CC_BASS2_RESO = 28
CC_BASS2_ENVMOD = 29
CC_MASTER_DRIVE = 40
CC_DJ_FILTER = 42
CC_DELAY_MIX = 43
CC_DELAY_FB = 44
CC_REVERB_MIX = 45
CC_DUB_THROW = 48
CC_ISO_KILL_LOW = 49

PRESET_ORDER = ("buildup", "acid303", "tekno", "arrange", "gridlock", "kick303", "paper1", "learn")
PRESET_TITLES = {
    "buildup":  "1: BUILD-UP & DROP",
    "acid303":  "2: DUAL 303 ACID JAM",
    "tekno":    "3: TEKNO SOUND SYSTEM",
    "arrange":  "4: LIVE ARRANGEMENT",
    "gridlock": "5: GRIDLOCK (8 FINGERS)",
    "kick303":  "6: KICK + 303 ONLY",
    "paper1":   "7: PAPER 1 (ARUCO)",
    "learn":    "L: MIDI LEARN (4 CC)",
}

# Exact A4 Portrait geometry matching oldschoolbox-paper-pad-a4.svg (v3)
PAGE_W_MM = 210.0
PAGE_H_MM = 297.0
SCALE_PX_PER_MM = 2.0
WARP_W = int(PAGE_W_MM * SCALE_PX_PER_MM)  # 420 px
WARP_H = int(PAGE_H_MM * SCALE_PX_PER_MM)  # 594 px

MARKER_CENTERS_MM = {
    0: (16.0, 16.0),
    1: (PAGE_W_MM - 16.0, 16.0),
    2: (PAGE_W_MM - 16.0, PAGE_H_MM - 16.0),
    3: (16.0, PAGE_H_MM - 16.0),
}

_GX, _GY = 12.0, 28.0
_GW, _GH = PAGE_W_MM - 2 * _GX, PAGE_H_MM - 56.0
_GAP = 3.5
_CW = (_GW - 3 * _GAP) / 4.0
_CH = (_GH - 7 * _GAP) / 8.0


@dataclass(frozen=True)
class BarSpec:
    cc: int
    label: str
    hand: str  # "Right" or "Left"


@dataclass(frozen=True)
class HandFeatures:
    x: float
    y: float
    pinch: float
    is_pinched: bool
    is_fist: bool
    fingers: int
    finger_bits: tuple[bool, bool, bool, bool] = (True, True, True, True)


@dataclass(frozen=True)
class PaperPad:
    pad_id: str
    label: str
    kind: str  # "channel", "sampler_a", "sampler_b", "fx", "util"
    index: int
    rect_px: tuple[int, int, int, int]


@dataclass
class PaperConfig:
    threshold: float = 34.0
    cooldown_sec: float = 0.18
    min_area: float = 0.15
    trigger_mode: str = "trigger"  # "trigger" or "mute"
    use_clahe: bool = True
    aruco_interval: int = 6        # re-detect markers every N frames once locked


PRESET_BARS: dict[str, tuple[BarSpec, ...]] = {
    "buildup": (
        BarSpec(CC_DJ_FILTER,    "DJ Wash",  "Right"),
        BarSpec(CC_REVERB_MIX,   "Reverb",   "Right"),
        BarSpec(CC_DELAY_MIX,    "Delay",    "Right"),
        BarSpec(CC_DELAY_FB,     "Dly FB",   "Right"),
        BarSpec(CC_DUB_THROW,    "DubThrow", "Right"),
        BarSpec(CC_ISO_KILL_LOW, "KillLow",  "Left"),
    ),
    "acid303": (
        BarSpec(CC_BASS2_CUTOFF, "Acid Cut", "Right"),
        BarSpec(CC_BASS2_RESO,   "Acid Res", "Right"),
        BarSpec(CC_BASS2_ENVMOD, "Acid Env", "Right"),
        BarSpec(CC_BASS1_CUTOFF, "Bass Cut", "Left"),
        BarSpec(CC_BASS1_RESO,   "Bass Res", "Left"),
        BarSpec(CC_BASS1_DECAY,  "Bass Dec", "Left"),
    ),
    "tekno": (
        BarSpec(CC_DJ_FILTER,    "DJ Filt",  "Right"),
        BarSpec(CC_MASTER_DRIVE, "Mst Drv",  "Right"),
        BarSpec(CC_DELAY_MIX,    "Dly Mix",  "Right"),
        BarSpec(CC_KICK_DRIVE,   "Kick Drv", "Left"),
        BarSpec(CC_KICK_RUMBLE,  "Rumble",   "Left"),
        BarSpec(CC_KICK_DECAY,   "Kick Dec", "Left"),
    ),
    "arrange": (),
    "gridlock": (),
    "kick303": (
        BarSpec(CC_KICK_DRIVE,   "Kick Drv", "Left"),
        BarSpec(CC_KICK_TUNE,    "Kick Tun", "Left"),
        BarSpec(CC_KICK_RUMBLE,  "Rumble",   "Left"),
        BarSpec(CC_BASS2_CUTOFF, "303 Cut",  "Right"),
        BarSpec(CC_BASS2_RESO,   "303 Res",  "Right"),
        BarSpec(CC_BASS2_ENVMOD, "303 Env",  "Right"),
    ),
    "paper1": (),
    "learn": (
        BarSpec(20, "Right X", "Right"),
        BarSpec(21, "Right Y", "Right"),
        BarSpec(22, "Left X",  "Left"),
        BarSpec(23, "Left Y",  "Left"),
    ),
}


def _cell_rect_px(row: int, col: int) -> tuple[int, int, int, int]:
    x = _GX + col * (_CW + _GAP)
    y = _GY + row * (_CH + _GAP)
    s = SCALE_PX_PER_MM
    return (int(round(x * s)), int(round(y * s)), int(round((x + _CW) * s)), int(round((y + _CH) * s)))


def build_v3_pads() -> tuple[list[PaperPad], tuple[int, int, int, int]]:
    pads: list[PaperPad] = []
    ch_names = ("KICK", "SNARE", "HATS", "TOM", "PERC 1", "PERC 2", "BASS", "ACID")
    for i, name in enumerate(ch_names):
        r, c = divmod(i, 4)
        pads.append(PaperPad(f"ch_{i}", f"{i + 1} {name}", "channel", i, _cell_rect_px(r, c)))
    for i in range(4):
        pads.append(PaperPad(f"sa_{i}", f"SMPL A P{i + 1}", "sampler_a", i, _cell_rect_px(2, i)))
    for i in range(4):
        pads.append(PaperPad(f"sb_{i}", f"SMPL B P{i + 1}", "sampler_b", i, _cell_rect_px(3, i)))
    for i, name in enumerate(ch_names):
        r, c = divmod(i, 4)
        pads.append(PaperPad(f"fx_{i}", f"FX {name}", "fx", i, _cell_rect_px(4 + r, c)))

    for r, c, pid, lbl, idx in (
        (6, 2, "play",      "PLAY/STOP", 0),
        (6, 3, "fill",      "FILL 1B",   1),
        (7, 2, "kill_low",  "KILL LOW",  2),
        (7, 3, "dub_throw", "DUB THROW", 3),
    ):
        pads.append(PaperPad(pid, lbl, "util", idx, _cell_rect_px(r, c)))

    s = SCALE_PX_PER_MM
    cx0 = int(round(_GX * s))
    cy0 = int(round((_GY + 6 * (_CH + _GAP)) * s))
    cx1 = int(round((_GX + 2 * _CW + _GAP) * s))
    cy1 = int(round((_GY + 6 * (_CH + _GAP) + 2 * _CH + _GAP) * s))
    return pads, (cx0, cy0, cx1, cy1)
