# Ash Nazg

Slide a ring onto your finger and vanish from your webcam, as in *The Lord of the Rings*.
Works as a local preview or as a virtual camera in Meet, Zoom and other apps.

Only your hands are tracked. The ring itself is a prop: any ring will do, or none.

| Platform | Status |
|---|---|
| Linux (developed on Pop!_OS 22.04, X11) | Effect, gesture and virtual camera tested separately with test images and simulated hands |
| macOS 15+ on Apple Silicon | Dependencies have builds for it, but not yet run on a Mac |

## Setup

Both platforms need [uv](https://docs.astral.sh/uv/), which installs Python and the dependencies on first run.

The `models/` folder must contain these three files. If it doesn't, download them from the project folder:

```bash
mkdir -p models && cd models
B=https://storage.googleapis.com/mediapipe-models
curl -fLO $B/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
curl -fLO $B/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
curl -fLO $B/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite
cd ..
```

### Linux

The commands below are for Debian, Ubuntu and Pop!_OS.

1. Install uv:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Install and load the virtual camera driver (not needed for the preview alone):

   ```bash
   sudo apt install v4l2loopback-dkms v4l-utils
   sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="Ash Nazg" exclusive_caps=1
   ```

   `exclusive_caps=1` is needed for Chrome to list the camera.

3. Optional: load it at every boot:

   ```bash
   echo v4l2loopback | sudo tee /etc/modules-load.d/v4l2loopback.conf
   echo 'options v4l2loopback devices=1 video_nr=10 card_label="Ash Nazg" exclusive_caps=1' | sudo tee /etc/modprobe.d/v4l2loopback.conf
   ```

4. Run it:

   ```bash
   uv run ash_nazg.py                         # preview only
   uv run ash_nazg.py --output /dev/video10   # preview + virtual camera
   ```

5. In Meet, go to Settings → Video and choose **Ash Nazg**.

### macOS

Requires Apple Silicon and macOS 15 or later. If you copy the project from another machine, leave out `.venv`.

1. Install uv, and OBS 30 or later for its virtual camera (OBS is not needed for the preview alone):

   ```bash
   brew install uv
   brew install --cask obs
   ```

2. Open OBS, click **Start Virtual Camera**, and approve the system extension in System Settings if asked.
   Then click **Stop Virtual Camera** and quit OBS. This is needed only once.

3. Run it, and allow camera access for your terminal when asked:

   ```bash
   uv run ash_nazg.py            # preview only
   uv run ash_nazg.py --output   # preview + virtual camera
   ```

4. In Meet, go to Settings → Video and choose **OBS Virtual Camera**. Keep OBS closed while the script runs.

## Usage

1. Press **B** and step out of frame within 5 seconds so the empty room is captured. Without this, the area
   behind you is a blurry guess. Do it again if the camera moves.
2. **Vanish:** pinch at a fingertip of your other hand, rest there for an instant, and slide down to the knuckle.
   Any finger except the thumb works.
3. **Return:** once vanished, move your hands from together to apart, with both visible.

| State | Moves on when |
|---|---|
| `VISIBLE` | A pinch slides from fingertip to knuckle |
| `VANISHING` (1.5 s) | The animation ends |
| `VANISHED` | Your hands go from together to apart |
| `APPEARING` (0.9 s) | The animation ends |

If your hands part during `VANISHING`, you stay vanished. Bring them together and part them again to return.
While a hand is out of sight, nothing changes.

Keys work while the preview window is focused:

| Key | Action |
|---|---|
| B | Capture the empty room |
| V | Vanish or return without the gesture |
| R | Reset to visible |
| D | Show state, tracking and fps |
| M | Mirror the preview |
| Q or Esc | Quit (also stops the virtual camera) |

Other apps receive the unmirrored video with the effect, without the on-screen text. Set up before joining a call:
others can see you step out during the room capture.

## Options

| Option | Meaning |
|---|---|
| `--camera` | Camera path or index. Default: `/dev/video0` on Linux, `0` on macOS |
| `--width`, `--height` | Capture size. Default: 1280×720 |
| `--output [DEVICE]` | Also stream to a virtual camera. With no value, the first one available is used |

## Troubleshooting

- **Can't open the camera:** close other apps using it. On macOS, also check System Settings → Privacy & Security →
  Camera, then restart the terminal.
- **Wrong camera:** try `--camera 1` on macOS, or another `/dev/videoN` on Linux.
- **Virtual camera not listed:** start the script first and keep it running, then restart Chrome.
- **`modprobe` says "Key was rejected" (Linux):** Secure Boot is blocking the unsigned driver.
- **Stretched picture or virtual camera won't start (macOS):** try `--width 1920 --height 1080`.
- **Low fps:** press D to check, then try `--width 960 --height 540`.
- **Gesture not recognized:** press D. The bottom line should say `sliding`, and `u=` must pass 0.60. A slide faster
  than about 0.3 s is missed.
- **Vanishes by accident:** fiddling with your fingers can look like the gesture. Press V to come back.
- **Something behind you doesn't move while vanished:** after a room capture, the vanished picture is that still image.
