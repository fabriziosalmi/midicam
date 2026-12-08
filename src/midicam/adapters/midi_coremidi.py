"""CoreMIDI virtual port adapter implementing MidiOutputPort."""

from __future__ import annotations

import rtmidi

from midicam.domain.models import (
    CC_DELAY_MIX,
    CC_DJ_FILTER,
    CC_DUB_THROW,
    CC_ISO_KILL_LOW,
    CC_REVERB_MIX,
    CH1_STATUS_CC,
    CH1_STATUS_NOTE_OFF,
    CH1_STATUS_NOTE_ON,
    CH2_STATUS_NOTE_OFF,
    CH2_STATUS_NOTE_ON,
    CH10_STATUS_NOTE_OFF,
    CH10_STATUS_NOTE_ON,
    CH16_CC_GRIDLOCK_DIV,
    CH16_CC_GRIDLOCK_HI,
    CH16_CC_GRIDLOCK_LO,
    CH16_STATUS_CC,
    CH16_STATUS_NOTE_OFF,
    CH16_STATUS_NOTE_ON,
    DRUM_NOTES,
)


def list_midi_ports() -> tuple[list[str], list[str]]:
    """Return available CoreMIDI / rtmidi (input_ports, output_ports)."""
    midi_in = rtmidi.MidiIn()
    midi_out = rtmidi.MidiOut()
    try:
        return list(midi_in.get_ports()), list(midi_out.get_ports())
    finally:
        midi_in.close_port()
        midi_out.close_port()


class CoreMidiAdapter:
    """Virtual CoreMIDI sender with EMA smoothing, change-only deadband, and snap-back."""

    def __init__(self, port_name: str, alpha: float = 0.25, midi_out: object | None = None) -> None:
        self.port_name = port_name
        self.alpha = max(0.05, min(1.0, alpha))
        self.midi = midi_out if midi_out is not None else rtmidi.MidiOut()
        self.midi.open_virtual_port(port_name)
        self._closed = False
        self._ema: dict[int, float] = {}
        self._last_sent: dict[int, int] = {}
        self._last_ch16_cc: dict[int, int] = {}
        self.last_tx: str = "TX: --"
        self.tx_count: int = 0

    def send_cc(self, cc: int, norm_value: float) -> int:
        clamped = max(0.0, min(1.0, norm_value))
        prev = self._ema.get(cc, clamped)
        smoothed = prev + self.alpha * (clamped - prev)
        self._ema[cc] = smoothed
        val = int(round(smoothed * 127))
        if self._last_sent.get(cc) != val:
            self.midi.send_message([CH1_STATUS_CC, cc & 0x7F, val & 0x7F])
            self._last_sent[cc] = val
            self.tx_count += 1
            self.last_tx = f"TX: CC{cc}={val}"
        return val

    def force_cc(self, cc: int, val_0_127: int) -> int:
        val = max(0, min(127, int(val_0_127)))
        self._ema[cc] = val / 127.0
        if self._last_sent.get(cc) != val:
            self.midi.send_message([CH1_STATUS_CC, cc & 0x7F, val & 0x7F])
            self._last_sent[cc] = val
            self.tx_count += 1
            self.last_tx = f"TX: CC{cc}={val}"
        return val

    def last_value(self, cc: int) -> int:
        return self._last_sent.get(cc, 0)

    def trigger_ch16_note(self, note: int, velocity: int = 127) -> None:
        self.midi.send_message([CH16_STATUS_NOTE_ON, note & 0x7F, velocity & 0x7F])
        self.midi.send_message([CH16_STATUS_NOTE_OFF, note & 0x7F, 0])
        self.tx_count += 1
        self.last_tx = f"TX: Ch16 N{note}"

    def trigger_voice_note(self, ch_idx: int, velocity: int = 120) -> None:
        if 0 <= ch_idx < 6:
            note = DRUM_NOTES[ch_idx]
            self.midi.send_message([CH10_STATUS_NOTE_ON, note, velocity & 0x7F])
            self.midi.send_message([CH10_STATUS_NOTE_OFF, note, 0])
            self.tx_count += 1
            self.last_tx = f"TX: Drum N{note}"
        elif ch_idx == 6:
            self.midi.send_message([CH1_STATUS_NOTE_ON, 36, velocity & 0x7F])
            self.midi.send_message([CH1_STATUS_NOTE_OFF, 36, 0])
            self.tx_count += 1
            self.last_tx = "TX: Bass1 N36"
        elif ch_idx == 7:
            self.midi.send_message([CH2_STATUS_NOTE_ON, 48, velocity & 0x7F])
            self.midi.send_message([CH2_STATUS_NOTE_OFF, 48, 0])
            self.tx_count += 1
            self.last_tx = "TX: Acid N48"

    def send_ch16_cc(self, cc: int, val: int, force: bool = False) -> None:
        v = max(0, min(127, int(val)))
        if force or self._last_ch16_cc.get(cc) != v:
            self.midi.send_message([CH16_STATUS_CC, cc & 0x7F, v & 0x7F])
            self._last_ch16_cc[cc] = v
            self.tx_count += 1
            self.last_tx = f"TX: Ch16 CC{cc}={v}"

    def send_gridlock_mask(self, mute_mask: int, force: bool = False) -> None:
        self.send_ch16_cc(CH16_CC_GRIDLOCK_LO, mute_mask & 0x0F, force=force)
        self.send_ch16_cc(CH16_CC_GRIDLOCK_HI, (mute_mask >> 4) & 0x0F, force=force)

    def set_gridlock_div(self, div_code: int) -> None:
        self.send_ch16_cc(CH16_CC_GRIDLOCK_DIV, div_code, force=True)

    def reset_neutral(self) -> None:
        self.force_cc(CC_DJ_FILTER, 64)
        self.force_cc(CC_REVERB_MIX, 0)
        self.force_cc(CC_DELAY_MIX, 0)
        self.force_cc(CC_DUB_THROW, 0)
        self.force_cc(CC_ISO_KILL_LOW, 0)

    def close(self) -> None:
        if not self._closed:
            self.midi.close_port()
            self._closed = True
