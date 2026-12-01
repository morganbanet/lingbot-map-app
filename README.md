# Phone Mapper

Point your phone's camera around a room and watch a 3D map of it build up on
your PC, which you can then fly around, save and export.

The reconstruction is done by [LingBot-Map 2.0](https://github.com/Robbyant/lingbot-map-v2)
(streaming model: camera frames in, camera pose and depth out), running locally
on an AMD Radeon GPU.

```
Android Chrome ──HTTPS/WSS (Wi-Fi)──► PhoneMapper.exe (C++) ──ws://localhost──► worker (Python, WSL2)
 camera → JPEG frames                  phone link + QR code                      LingBot-Map 2.0 on ROCm
                                       OpenGL 3D viewer  ◄──── poses + points ───┘
```

## Requirements

- Windows 11 with WSL2.
- An AMD Radeon graphics card that AMD supports for ROCm on WSL (RX 7000 and
  9000 series; see AMD's [compatibility list](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html)),
  with 12 GB of memory or more and the Adrenalin 26.2.2 driver or newer. This
  has only been run on an RX 7700 XT. An NVIDIA machine can be used instead,
  see [How it runs on a Radeon](#how-it-runs-on-a-radeon).
- About 30 GB of free disk space for the model and AMD's GPU libraries.
- A phone and PC on the same Wi-Fi, for live scanning. Videos and images need
  no phone.

## Installing

1. Download `PhoneMapper-<version>-win64.zip` from the
   [releases page](https://github.com/morganbanet/lingbot-map-app/releases) and
   extract it to a folder on a local drive.
2. Run `setup.cmd` once. It creates a separate WSL distro (`Ubuntu-24.04`),
   installs AMD's ROCm libraries and PyTorch in it, and downloads LingBot-Map
   2.0 and its weights: about 12 GB of downloads. Details are under
   [Setting up the model](#setting-up-the-model).
3. Allow the app through Windows Firewall so the phone can reach it. If Windows
   does not ask when the app first starts (it does not when the network is
   marked *Public*), run this in PowerShell **as Administrator**, with the path
   to where you extracted it:

   ```powershell
   New-NetFirewallRule -DisplayName "Phone Mapper" -Direction Inbound -Program "C:\path\to\PhoneMapper\bin\PhoneMapper.exe" -Protocol TCP -LocalPort 8443 -RemoteAddress LocalSubnet -Action Allow -Profile Any
   ```

Windows may warn that the app is from an unknown publisher: the download is
not code-signed. To build it yourself instead, see [Building](#building).

## Using it

1. Run `start.cmd`. The window opens straight away; the model takes about half
   a minute to load ("Model ready").
2. Scan the QR code with your phone (same Wi-Fi as the PC). The browser shows a
   security warning, because the PC uses a self-signed certificate. This is
   expected and needed once per browser:
   - **Chrome:** "Your connection is not private" → *Advanced* → *Proceed*.
   - **Firefox:** the page is titled "Secure connection failed" → *Advanced* →
     *Accept the Risk and Continue*.

   If the page has no *Advanced* option, it is a real connection failure: note
   the error code it shows and run `scripts/tls-check.sh` (see Testing).
3. Tap **Start camera** on the phone, allow camera access, hold the phone
   sideways (landscape).
4. Press **Start scan** on the PC. Step slowly sideways until "Getting started
   8/8" completes, then walk around.

If the phone's browser times out instead of showing that warning, Windows
Firewall is blocking it: see step 3 of [Installing](#installing).

**Scanning well.** The model measures depth from the camera *moving*, so
sideways steps work and turning on the spot does not. Go slowly, keep the
scene well lit, and overlap areas you have already covered.

**The map lags behind you, on purpose.** The phone sends 5 frames a second and
the model handles about 3 on an RX 7700 XT. Every frame is processed, in
order, because the model follows the camera from frame to frame: skipping
ahead while it is busy makes it lose track (measured below). So frames queue
up while you walk (*Behind* in the app, and on the phone) and the map catches
up when you pause. *Stop scan* finishes the queued frames first; press it
again (*Stop now*) to discard them. Frames that look the same as the previous
one are skipped, so standing still costs nothing.

**Viewer.** Drag to orbit, right-drag to pan, scroll to zoom, `W A S D` / `Q E`
to fly (`Shift` is faster), double-click a point to orbit around it. `C` (or
*Show camera*) shows or hides the camera markers and path. *Hide
uncertain* removes low-confidence points such as sky and reflections.

**Videos and images instead of the phone.** *Open video...* and *Open
images...* (or dropping files or a folder onto the window) build the map from
files with the same Detail and Keyframes settings. The model worker reads them
itself, so what phones record (H.264 and HEVC in .mp4/.mov) works without extra
Windows codecs.

- *Video frames/s* is how many frames of each second of footage are used.
  3 suits a slow walk-through; raise it for faster camera movement. Processing
  runs at about 3 frames a second, so a 2-minute video at 3 frames/s takes
  roughly 2 minutes.
- Images are used in name order (frame2 before frame10) and need to overlap
  like frames of a walk-through. A handful of unrelated photos will not work.
- Record videos in landscape. A portrait video is processed upright with the
  model's input turned on its side, which the model was not shown to handle:
  the one portrait test here (a narrow crop of the apartment footage)
  reconstructed poorly.
- Files must be on a local drive. Network shares are not visible to the worker.

**Scan settings** (set before pressing Start scan).

- *Detail*: how many points each keyframe contributes. *Low*, *Medium* and
  *High* keep every 4th, 3rd and 2nd pixel of the model's 512x288 depth map in
  each direction; *Ultra* keeps all of them (about 145,000 points a keyframe).
  *Full* asks the phone for 1280x720 frames, enlarges each depth map 2x and
  colours it from the sharper frame: four times the points of Ultra, with real
  extra colour detail. Its geometry is interpolated, not more accurate, and it
  costs about 9 MB a keyframe, so it suits one or two rooms on good Wi-Fi.
- *Keyframes*: *Fewer*, *Normal* or *More*. More stores a keyframe after less
  camera movement: denser coverage, but the 1,024-keyframe limit comes sooner.

Points are drawn at the size of the pixel they came from, so surfaces look
solid at any setting. The model's own resolution is the ceiling on geometric
detail.

**View settings** (change any time, kept between runs in
`%APPDATA%\PhoneMapper\settings.json`; *Reset settings* restores the defaults).

- *Points*: size, *Hide uncertain*, colour by *Photo*, *Height* or
  *Confidence*, brightness and saturation.
- *Slice*: *Cut ceiling* and *Cut floor* hide the top or bottom of the scene;
  *Max range* hides points that were far from the camera when it saw them,
  which are the least accurate.
- *Camera and scene*: field of view, fly speed, camera marker size and
  background colour.

**Files.** *Save scan* writes a `.pmscan` you can reopen here; *Export PLY*
writes the visible points for MeshLab, CloudCompare or Blender.

### Limits

- Scale is arbitrary: the map has the right shape but is not in metres.
- A scan holds at most 1,024 keyframes. Start a new scan to continue past that.
- The model uses about 6 GB of the card's 12 GB. If other apps fill the rest it
  slows down sharply; the app says so when a frame takes over 1.5 s.
- LingBot-Map 2.0's code and weights are licensed CC BY-NC 4.0: non-commercial
  use only.

### When a scan goes wrong

The worker logs one line per frame of every scan (timings, camera position,
confidence; no images) to `~/phone-mapper/logs` in the WSL distro.
`scripts/scan-log.py`, run with `python3` inside that distro, summarises the
latest one minute by minute.

Tick *Record camera frames* before a scan to also keep its images in
`%APPDATA%\PhoneMapper\recording`. A recording can be replayed through the app
exactly as the phone sent it:
`bin\PhoneMapper.exe --replay <that folder> --replay-fps 5`.

## Layout

| Path | What |
| --- | --- |
| `app/src/` | The desktop app: Win32 + OpenGL 3.3 + Dear ImGui (`main.cpp`), the viewer (`viewer.cpp`), networking (`net.cpp`), Windows services (`platform.cpp`), data formats (`scan.cpp`) |
| `app/web/` | The capture page the phone loads |
| `app/third_party/` | Vendored sources, pinned: Dear ImGui 1.93.1, Mongoose 7.24, nlohmann/json 3.12.0, QR-Code-generator 1.8.0, stb |
| `worker/` | Python inference service: `server.py` (WebSocket), `mapper.py` (keyframes, depth → points), `portable_cache.py` (see below) |
| `scripts/` | WSL setup and launch scripts, GPU check and benchmarks |
| `bin/PhoneMapper.exe` | Build output |

## Building

Needs Visual Studio with the *Desktop development with C++* workload. No CMake.

```
app\build.cmd          build bin\PhoneMapper.exe
app\build.cmd test     also run the C++ unit tests
app\build.cmd clean    delete intermediates
scripts\package.ps1    build and zip a release into dist\
```

## Setting up the model

`setup.cmd` does this in one go. The worker lives in its own WSL distro so it
cannot disturb anything else on the PC. The steps it runs:

1. `wsl --install Ubuntu-24.04 --no-launch`, unless that distro already exists.
2. `scripts/setup-root.sh` as root: installs AMD's ROCm 7.2.1 runtime (about
   5 GB to download, 18 GB on disk) and `librocdxg`, which connects ROCm to the
   Windows Radeon driver, and creates an unprivileged `mapper` user.
3. `scripts/setup-worker.sh` as `mapper`: creates a Python environment with
   AMD's PyTorch 2.9.1 build, clones LingBot-Map 2.0 into `~/phone-mapper/`
   and downloads its weights (4.6 GB, checksum verified by upstream's
   `download_model.py`).

The two scripts are safe to run again; they skip what is already done. They
were written from the steps that worked on one PC and have not been re-run on
a clean machine as a whole, so expect to read their output if something
fails. `scripts/gpu-check.py`, run with the environment's Python inside the
distro, shows whether PyTorch can see the graphics card.

## How it runs on a Radeon

LingBot-Map 2.0 is written for NVIDIA: it requires CUDA and FlashInfer, an
NVIDIA-only attention library. Upstream's files are not modified; instead
`worker/model_loader.py` rebinds two names at load time:

- **`PagedKVCache` → `worker/portable_cache.py`.** The same transactional
  cache (initial 8 frames kept forever, a 64-keyframe sliding window, every
  frame's special tokens) with the attention computed in plain PyTorch. Tests
  compare it against a brute-force reference across random
  append / non-keyframe / failure sequences.
- **`F.scaled_dot_product_attention`**, for the one-off attention over the
  initial frames, because PyTorch's fallback for it on ROCm is slow and needs
  3.7 GB of temporary memory.

Measured on the RX 7700 XT (`scripts/attention-bench*.py`), three things
mattered: PyTorch's stock attention was 4× slower than writing it out; softmax
over the first dimension was 100× slower than over the last; and letting
PyTorch allocate a differently sized temporary every keyframe fragmented GPU
memory until it spilled into system RAM. The cache therefore writes into a
preallocated scratch buffer.

### Measured on the repo's multi-room apartment walk (480 frames)

`scripts/run-sims.sh` replays an image sequence through the live mapping logic
(`worker/live_sim.py`) and scores the camera path against a reference run in
which every frame is a keyframe. Error is a percentage of the path length.

| Delivery | Frames processed | Error (RMS / worst) |
| --- | ---: | ---: |
| Every frame in order (what the app does) | 480 | 0.20 % / 1.5 % |
| Newest frame only, camera 2x faster than the model | 241 | 0.25 % / 2.2 % |
| Newest frame only, camera 4x faster than the model | 121 | 2.72 % / 10.6 % |
| Every frame, 32-keyframe window (the default) | 480 | 0.21 % / 2.3 % |

The first version of this app sent only the newest frame, at 10 frames a
second from the phone: it mapped one room and lost track on the way out. The
32-keyframe window (the checkpoint was trained with 64) costs no accuracy on
this walk, runs 1.45x faster (about 345 ms a frame) and needs 6.1 GB instead
of 7.8 GB; pass `--sliding-window 64` to `worker/server.py` to change it.

To use an NVIDIA machine instead, run `worker/server.py --backend flashinfer
--host 0.0.0.0` there with upstream's normal install, and start the app with
`--no-worker --worker-url ws://<that-machine>:8765`.

## Testing

`app\build.cmd test` runs the C++ unit tests. The worker's tests run inside the
WSL distro, from the project's `worker` folder as WSL sees it:

```
source ~/phone-mapper/venv/bin/activate
python -m pytest -q tests -p no:cacheprovider
```

The app can also test itself end to end without a phone, replaying an image
folder through the same path as camera frames and saving screenshots plus a
`summary.json`:

```
bin\PhoneMapper.exe --replay <folder of images> --replay-fps 3 --self-test <output folder>
bin\PhoneMapper.exe --mock ...        same, with synthetic data instead of the GPU model
```

`worker/smoke_test.py` runs the model alone on an image folder and reports
speed and memory.

`scripts/tls-check.sh <pc-address>` checks the phone link against NSS, the TLS
library Firefox uses, while the app is running (needs `libnss3-tools` in WSL).
The bundled Mongoose carries one local fix for this, described in
`app/third_party/mongoose/PATCHES.md`.

## Licence

Phone Mapper is free software, licensed under the GNU General Public License,
version 2: see [LICENSE](LICENSE). It comes with no warranty.

Version 2 specifically, because the app links Mongoose, which is offered under
GPL version 2 (or a commercial licence). The other bundled libraries (Dear
ImGui, nlohmann/json, QR-Code-generator, stb) are MIT or public domain. Their
notices are in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

LingBot-Map 2.0 is not part of this repository or its downloads. Setup fetches
it from its authors, who license the code and weights under CC BY-NC 4.0, so
using Phone Mapper with it is limited to non-commercial purposes.
