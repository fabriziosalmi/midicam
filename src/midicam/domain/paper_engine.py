"""Pure domain router translating Paper Pad hits and Chaos X-Y into MIDI events."""

from __future__ import annotations

from midicam.domain.models import (
    CC_DELAY_MIX,
    CC_DJ_FILTER,
    CC_DUB_THROW,
    CC_ISO_KILL_LOW,
    CC_REVERB_MIX,
    NOTE_FILL,
    NOTE_MUTE_KICK,
    NOTE_PLAY,
    PaperPad,
)
from midicam.domain.ports import MidiOutputPort


class PaperMidiRouter:
    """Stateless-friendly router with clean Spring-Back and momentary edge tracking."""

    def __init__(self, midi_out: MidiOutputPort) -> None:
        self.midi = midi_out
        self._chaos_engaged = False
        self._kill_low = False
        self._dub_throw = False

    def reset(self) -> None:
        """Release any held momentary CCs and Chaos Pad FX cleanly."""
        if self._kill_low:
            self.midi.force_cc(CC_ISO_KILL_LOW, 0)
            self._kill_low = False
        if self._dub_throw:
            self.midi.force_cc(CC_DUB_THROW, 0)
            self._dub_throw = False
        if self._chaos_engaged:
            self.midi.force_cc(CC_DJ_FILTER, 64)
            self.midi.force_cc(CC_REVERB_MIX, 0)
            self.midi.force_cc(CC_DELAY_MIX, 0)
            self._chaos_engaged = False

    def route(
        self,
        fired_pads: list[PaperPad],
        momentary: dict[str, bool],
        chaos_xy: tuple[float, float] | None,
        trigger_mode: str,
        paused: bool,
    ) -> str:
        if paused:
            self.reset()
            return ""

        flash = ""
        for pad in fired_pads:
            if pad.kind == "channel":
                if trigger_mode == "trigger":
                    self.midi.trigger_voice_note(pad.index)
                    flash = f"HIT {pad.label}"
                else:
                    self.midi.trigger_ch16_note(NOTE_MUTE_KICK + pad.index)
                    flash = f"MUTE {pad.label}"
            elif pad.kind in ("sampler_a", "sampler_b"):
                self.midi.trigger_voice_note(4 if pad.kind == "sampler_a" else 5)
                flash = f"HIT {pad.label}"
            elif pad.kind == "fx":
                self.midi.trigger_ch16_note(NOTE_MUTE_KICK + pad.index)
                flash = f"FX {pad.label}"
            elif pad.pad_id == "play":
                self.midi.trigger_ch16_note(NOTE_PLAY)
                flash = "PLAY / STOP"
            elif pad.pad_id == "fill":
                self.midi.trigger_ch16_note(NOTE_FILL)
                flash = "FILL 1B"

        kl = momentary.get("kill_low", False)
        if kl != self._kill_low:
            self.midi.force_cc(CC_ISO_KILL_LOW, 127 if kl else 0)
            self._kill_low = kl
            if kl:
                flash = "KILL LOW"

        dt = momentary.get("dub_throw", False)
        if dt != self._dub_throw:
            self.midi.force_cc(CC_DUB_THROW, 127 if dt else 0)
            self._dub_throw = dt
            if dt:
                flash = "DUB THROW"

        if chaos_xy is not None:
            cx, cy = chaos_xy
            self.midi.send_cc(CC_DJ_FILTER, cx)
            self.midi.send_cc(CC_REVERB_MIX, cy * 0.80)
            self.midi.send_cc(CC_DELAY_MIX, cy * 0.70)
            self._chaos_engaged = True
        elif self._chaos_engaged:
            self.midi.force_cc(CC_DJ_FILTER, 64)
            self.midi.force_cc(CC_REVERB_MIX, 0)
            self.midi.force_cc(CC_DELAY_MIX, 0)
            self._chaos_engaged = False

        return flash
