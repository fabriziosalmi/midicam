# MidiCam

Standalone macOS webcam-to-CoreMIDI controller designed natively for **OldSchoolBox MKII** and compatible with any CoreMIDI-capable synthesizer or DAW (Ableton Live, Logic Pro, Reaper, VCV Rack). MidiCam translates both **air-hand gestures** (via MediaPipe HandLandmarker) and **printed A4 paper drum/FX pads** (via OpenCV ArUco perspective warping) into low-latency virtual CoreMIDI messages without adding computer-vision dependencies to your audio engine.

## Highlights

- **Native macOS CoreMIDI & AVFoundation:** Creates a virtual CoreMIDI port (`OldSchoolBox Webcam` by default) with zero IAC Driver setup, uses `AVFoundation` with `CAP_PROP_BUFFERSIZE=1`, and auto-prefers an external webcam (`index 1`) before falling back to the built-in FaceTime camera (`index 0`).
- **Native OldSchoolBox MKII Integration:** Matches OldSchoolBox's `MidiControllerPresets::MidiCamDj` CC map, Channel 16 arrangement notes, and Gridlock quantized 8-channel mute bitmask (`Ch 16 CC 110/111/112`) out of the box.
- **Zero-Cost Lazy MediaPipe Loading:** Starting in `paper1` mode never initializes MediaPipe/LiteRT/XNNPACK until you switch to a hand-tracking preset (`1`-`6`, `L`).
- **Low-Contrast ArUco Paper Pad:** Tracks a printable A4 sheet (`210 x 297 mm`, 4 `DICT_4X4_50` corner markers) using CLAHE contrast enhancement with raw-grayscale fallback, sub-pixel corner refinement, Gaussian 3x3 denoising, and 6-frame marker re-detection cadence once locked.
- **Hexagonal Architecture:** Pure Python domain engines under `src/midicam/domain/` have zero OpenCV, MediaPipe, or CoreMIDI imports and are verified by headless unit and contract tests.

## Architecture

### Signal Flow & Hexagonal Boundaries

```mermaid
flowchart LR
    CAM["AVFoundation Webcam (macOS)"] --> APP["app.py (Event Loop & ControlDock)"]
    APP -->|Preset 7: paper1| ARUCO["ArucoPaperAdapter (CLAHE + Homography)"]
    APP -->|Presets 1-6, L| MP["MediaPipeHandAdapter (Lazy Loaded)"]

    subgraph DOMAIN["Pure Domain (zero OpenCV / MediaPipe / CoreMIDI)"]
        ARUCO --> PR["PaperMidiRouter"]
        MP --> DJ["DjControllerEngine"]
        PR --> PORT["MidiOutputPort Protocol"]
        DJ --> PORT
    end

    PORT --> MIDI["CoreMidiAdapter (EMA + Deadband)"]
    MIDI --> VPORT["Virtual CoreMIDI: OldSchoolBox Webcam"]
    VPORT --> OSB["OldSchoolBox MKII (Auto-Connect)"]
    VPORT --> DAW["Any macOS DAW / Synth"]
```

### MIDI Routing Map

```mermaid
flowchart LR
    MC["MidiCam Virtual CoreMIDI Port"] --> CH1["Ch 1: CC 14-49 (Kick, Dual 303, Master FX) + Bass 1 Note 36"]
    MC --> CH2["Ch 2: Acid / Bass 2 Note 48"]
    MC --> CH10["Ch 10: Drum Triggers (36, 38, 42, 45, 48, 50)"]
    MC --> CH16A["Ch 16 Notes: Mute 36-43, Solo 44-51, Scenes 52-55, Fill 56, Play 57"]
    MC --> CH16B["Ch 16 CC: Gridlock Mask 110/111 + Quantize Division 112"]
```

### Module Layout

```text
midicam (console script) / midicam.py (dev shim)
  -> src/midicam/app.py (composition root, CLI, signal & window lifecycle)
       |-- domain/ (pure Python, zero OpenCV / MediaPipe / CoreMIDI imports)
       |     |-- models.py       MIDI constants, HandFeatures, PaperPad, PaperConfig, A4 v3 geometry
       |     |-- ports.py        MidiOutputPort Protocol
       |     |-- dj_engine.py    Air-hand preset state machine (Spring-Back, Freeze, Deadzone, Gridlock)
       |     `-- paper_engine.py Paper pad hit / momentary / Chaos X-Y MIDI router
       |-- adapters/ (macOS hardware & I/O boundaries)
       |     |-- midi_coremidi.py    Virtual CoreMIDI output with EMA smoothing & change-only deadband
       |     |-- camera_avf.py       AVFoundation capture & macOS system_profiler camera discovery
       |     |-- vision_mediapipe.py Lazy-loaded MediaPipe HandLandmarker & atomic model cache
       |     |-- vision_aruco.py     ArUco 4x4 tracker with CLAHE boost, subpix refine, 6-frame cadence
       |     `-- ui_opencv.py        HUD & interactive ControlDock (mouse faders + clickable pills)
       `-- assets/
             `-- oldschoolbox-paper-pad-a4.svg (bundled printable A4 controller sheet)
```

## Requirements & Setup

- macOS (Apple Silicon or Intel), Python 3.12+, [`uv`](https://docs.astral.sh/uv/)
- Runtime dependencies: `mediapipe`, `opencv-python`, `python-rtmidi`

```bash
git clone https://github.com/fabriziosalmi/midicam.git
cd midicam
uv sync
```

Verify your macOS environment, CoreMIDI virtual port, cameras, and bundled assets:

```bash
uv run midicam --doctor
```

On first camera open, macOS will request Camera permission for your terminal app (`System Settings -> Privacy & Security -> Camera`).

## Quick Start

### With OldSchoolBox MKII (Native, Zero-Config)

1. Start MidiCam (defaults to `--preset paper1`, `--camera auto`, and `--port "OldSchoolBox Webcam"`):
   ```bash
   uv run midicam
   ```
2. Open OldSchoolBox Standalone.
3. OldSchoolBox automatically connects to `OldSchoolBox Webcam` when `Auto-Connect New MIDI Inputs` is enabled and loads the **`MidiCam DJ (Webcam Air Controller)`** CC preset if no CC mappings are active. You can verify active inputs and mapped CCs under `Settings Gear -> MIDI & HARDWARE`.

### With Any macOS DAW or Synth

1. Launch MidiCam in MIDI Learn mode (or any hand/paper preset) with a custom virtual port name if desired:
   ```bash
   uv run midicam --preset learn --port "MidiCam Virtual"
   ```
2. Enable `MidiCam Virtual` (or `OldSchoolBox Webcam`) as a MIDI Track/Remote input in Ableton Live, Logic Pro, Reaper, or VCV Rack.
3. Use keys `1`-`7` or `L` to switch presets live.

### Printable A4 Paper Pad

Export the bundled A4 ArUco sheet to your current directory (or any destination path) and print at **100% scale (A4 Portrait)**:

```bash
uv run midicam --export-pad
# or directly open paper/oldschoolbox-paper-pad-a4.svg from the repository
```

Keep all 4 corner ArUco markers (`IDs 0..3`) visible to the camera.

## CLI Reference

```bash
uv run midicam [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `--preset` | `paper1` | Starting preset: `paper1`, `buildup`, `acid303`, `tekno`, `arrange`, `gridlock`, `kick303`, `learn` |
| `--camera` | `auto` | Camera index (`0`, `1`, ...) or `auto` (tries external camera `1` first, then `0`) |
| `--port` | `OldSchoolBox Webcam` | Virtual CoreMIDI output port name |
| `--smooth` | `0.25` | EMA smoothing factor (`0.05`..`1.0`) |
| `--width` / `--height` | `960` / `540` | Capture resolution in pixels |
| `--flip-hands` | `False` | Swap Left/Right hand assignments in hand-tracking modes |
| `--model` | `~/Library/Caches/midicam/hand_landmarker.task` (or repo `models/`) | Path to MediaPipe HandLandmarker model (auto-downloaded atomically on first hand preset) |
| `--export-pad [DEST]` | `./oldschoolbox-paper-pad-a4.svg` | Copy the bundled A4 ArUco Paper Pad SVG to `DEST` and exit |
| `--list-cameras` | `False` | List detected macOS cameras via `system_profiler` and exit |
| `--list-midi` | `False` | List available CoreMIDI input/output ports and exit |
| `--list-presets` | `False` | List all presets and exit |
| `--doctor` | `False` | Run macOS environment, CoreMIDI, camera, and asset diagnostics and exit |
| `--self-test` | `False` | Run headless verification (MediaPipe, CoreMIDI, all 8 presets, low-contrast ArUco) and exit |
| `--version` | `False` | Print version and exit |

## Presets (Switch Live with Keys `1`-`7`, `L`)

### `1` - `buildup` (BUILD-UP & DROP)
- **Right Hand (Spring-Back):** Y controls a combined Wash-Out macro (`CC 42` DJ Filter 64..127 HP + `CC 45` Reverb Mix + `CC 43` Delay Mix), X controls `CC 44` Delay Feedback, tight pinch triggers momentary `CC 48` Dub Throw. Closing the fist or leaving the frame triggers instant Snap-Back (`DJ Filter -> 64`, `Reverb/Delay/Dub Throw -> 0`).
- **Left Hand:** Closed fist triggers momentary `CC 49` Kill Low; 5 fingers high (`Y > 0.78`, held 0.35s) triggers 1-Bar Fill (`Ch 16 Note 56`); 1-4 fingers (held 0.35s) queue Scene A-D (`Ch 16 Notes 52-55`).

### `2` - `acid303` (DUAL 303 ACID JAM)
- **Right Hand (ACID / Bass 2):** X = `CC 27` Cutoff, Y = `CC 28` Resonance, Pinch = `CC 29` EnvMod. Closed fist = Freeze/Hold.
- **Left Hand (BASS / Bass 1):** X = `CC 22` Cutoff, Y = `CC 23` Resonance, Pinch = `CC 25` Decay. Closed fist = Freeze/Hold.

### `3` - `tekno` (TEKNO SOUND SYSTEM)
- **Right Hand (Master):** X = `CC 42` bipolar DJ Filter with magnetic center deadzone (`43%..57%` snaps to exact `64` bypass), Y = `CC 40` Master Drive, Pinch = `CC 43` Delay Mix + `CC 44` Delay Feedback. Closed fist = Freeze/Hold.
- **Left Hand (Kick Sculpture):** X = `CC 17` Kick Drive, Y = `CC 19` Kick Rumble, Pinch = `CC 15` Kick Decay. Closed fist (held 0.35s) = 1-Bar Fill (`Ch 16 Note 56`).

### `4` - `arrange` (LIVE ARRANGEMENT)
- Pure Channel 16 arrangement control with zero continuous CC output.
- **Left Hand:** 1-4 fingers = Queue Scene A-D (`Ch 16 Notes 52-55`), closed fist = 1-Bar Fill (`Ch 16 Note 56`).
- **Right Hand:** 1-4 fingers = Mute Toggle on Kick (`36`), Snare (`37`), Bass (`42`), Acid (`43`); 5 fingers high = Kick Solo Toggle (`44`).

### `5` - `gridlock` (GRIDLOCK 8 FINGERS)
- 1:1 mapping of 8 non-thumb fingers to the 8 OldSchoolBox channels, quantized directly by OldSchoolBox's audio-thread clock via `Ch 16 CC 110/111` (8-bit absolute mute mask) and `Ch 16 CC 112` (quantize division):
  - **Left Hand (Index, Middle, Ring, Pinky):** `KICK`, `SNARE`, `HATS`, `TOM`
  - **Right Hand (Index, Middle, Ring, Pinky):** `PERC1`, `PERC2`, `BASS`, `ACID`
  - Finger UP = channel active, finger DOWN = channel muted. Press `G` to cycle `1B -> 1/2B -> 1/4B -> OFF`.

### `6` - `kick303` (KICK + 303 ONLY)
- **Left Hand (Kick):** X = `CC 17` Kick Drive, Y = `CC 14` Kick Tune, Pinch = `CC 19` Kick Rumble, Closed fist = momentary `CC 49` Kill Low.
- **Right Hand (303 ACID):** X = `CC 27` Cutoff, Y = `CC 28` Resonance, Pinch = `CC 29` EnvMod, Closed fist = Freeze/Hold.
- Press `I` to toggle Kick + 303 isolation (mutes channels 2-7 via Gridlock mask `0b01111110`).

### `7` - `paper1` (PAPER 1 ARUCO)
- Tracks [`paper/oldschoolbox-paper-pad-a4.svg`](paper/oldschoolbox-paper-pad-a4.svg) (`210 x 297 mm`, 4 ArUco `DICT_4X4_50` corner markers IDs `0..3`).
- Layout (4 columns x 8 rows):

```text
+-------------------------------------------------------------------+
| [ArUco ID 0]         OLDSCHOOLBOX PAPER PAD v3       [ArUco ID 1] |
+-----------------+-----------------+---------------+---------------+
| 1 KICK          | 2 SNARE         | 3 HATS        | 4 TOM         |  Rows 1-2:
| 5 PERC 1        | 6 PERC 2        | 7 BASS        | 8 ACID        |  Trigger / Mute
+-----------------+-----------------+---------------+---------------+
| SMPL A P1       | SMPL A P2       | SMPL A P3     | SMPL A P4     |  Rows 3-4:
| SMPL B P1       | SMPL B P2       | SMPL B P3     | SMPL B P4     |  Sampler A / B
+-----------------+-----------------+---------------+---------------+
| FX KICK         | FX SNARE        | FX HATS       | FX TOM        |  Rows 5-6:
| FX PERC 1       | FX PERC 2       | FX BASS       | FX ACID       |  Channel FX
+-----------------+-----------------+---------------+---------------+
|                                   | PLAY/STOP     | FILL 1B       |  Rows 7-8:
|       CHAOS PAD (X-Y Surface)     +---------------+---------------+  Chaos X-Y +
|   X: DJ Filter  |  Y: Rev / Dly   | KILL LOW      | DUB THROW     |  Live Controls
+-----------------+-----------------+---------------+---------------+
| [ArUco ID 3]               A4 Portrait               [ArUco ID 2] |
+-------------------------------------------------------------------+
```

- **Rows 1-2:** 8 Channels (`1 KICK`..`8 ACID`) - `TRIGGER` mode plays voice notes (`Ch 10` drums `36,38,42,45,48,50`, `Ch 1` Bass1 `36`, `Ch 2` Acid `48`); `MUTE` mode toggles `Ch 16 Notes 36-43`.
- **Rows 3-4:** `SAMPLER A` (`A1-A4`) and `SAMPLER B` (`B1-B4`).
- **Rows 5-6:** 8 Channel FX pads (`FX KICK`..`FX ACID`).
- **Rows 7-8 Left (2x2):** `CHAOS PAD` X-Y surface (`X -> CC 42` DJ Filter, `Y -> CC 45/43` Reverb/Delay with Spring-Back on lift).
- **Rows 7-8 Right (2x2):** `PLAY/STOP` (`Ch 16 Note 57`), `FILL 1B` (`Ch 16 Note 56`), `KILL LOW` (momentary `CC 49`), `DUB THROW` (momentary `CC 48`).

### `L` - `learn` (MIDI LEARN)
- Emits 4 clean CCs (`CC 20/21` Right X/Y, `CC 22/23` Left X/Y) with closed fist = Freeze/Hold for 1-click MIDI Learn in any DAW or synth.

## Interactive ControlDock & Keyboard Shortcuts

The bottom `ControlDock` in the OpenCV window provides real-time mouse controls:
- **Draggable faders:** `THRESH` (`10..75`, default `34`), `AREA %` (`5..55%`, default `15%`), `COOLDOWN` (`60..450 ms`, default `180 ms`), `SMOOTH` (`0.05..1.00`, default `0.25`).
- **Clickable pills:** `TRIG/MUTE`, `CLAHE/RAW`, `BG` (re-calibrate clean paper background), `LOCK` (re-lock ArUco homography), `CAM` (cycle webcam), `SNAP` (save PNG snapshot to `~/Desktop`).

| Key | Action |
|---|---|
| `1`-`7`, `L` | Switch preset (`buildup`, `acid303`, `tekno`, `arrange`, `gridlock`, `kick303`, `paper1`, `learn`) |
| `V` | Cycle available webcams (`0`, `1`, ...) |
| `T` | Toggle Paper Pad `TRIGGER` / `MUTE` mode |
| `K` | Toggle ArUco `CLAHE` contrast preprocessing |
| `B` / `C` | Re-calibrate Paper background / Re-lock ArUco markers |
| `+` / `-` | Decrease / increase Paper hit threshold (`THRESH`) |
| `G` | Cycle Gridlock quantization division (`1B`, `1/2B`, `1/4B`, `OFF`) |
| `I` | Toggle Kick + 303 isolation |
| `X` | Swap Left/Right hands |
| `Space` / `F` | Play/Stop (`Ch 16 Note 57`) / 1-Bar Fill (`Ch 16 Note 56`) |
| `P` / `R` | Pause/Resume MIDI output (resets active FX) / Reset FX to neutral |
| `Q` / `Esc` | Quit cleanly (resets FX to neutral) |

## Verification & Benchmarks

Run the unit/contract test suite, environment doctor, and end-to-end self-test:

```bash
uv run python -m unittest discover -s tests -v
uv run midicam --doctor
uv run midicam --self-test
```

Measured on Apple M4 Pro (macOS, Python 3.12.15, OpenCV 5.1.0, MediaPipe 1.2.3):
- `tests/test_midicam.py`: **16/16 PASS** in `< 0.1s` (all 8 presets, `CoreMidiAdapter` wire bytes, `extract_hand_features`, `ControlDock`, OldSchoolBox MKII MIDI contract, bundled SVG export, low-contrast CLAHE ArUco lock, speck rejection).
- `ArucoPaperAdapter` (`aruco_interval=6`, CLAHE + Gaussian 3x3): **`~1.35 ms/frame`** (~740 FPS theoretical throughput).
- `midicam --self-test`: **`SELF-TEST PASS: port='OldSchoolBox Webcam', presets=8/8, low-contrast CLAHE ArUco=4/4`**.

## License

MIT. See [LICENSE](LICENSE).
