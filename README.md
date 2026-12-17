# Hypnagogi

Hypnagogi is a fullscreen visual experiment inspired by the transition from wakefulness to sleep. Blue plasma slowly rotates as irregular waves travel inward. A separate pulse of light reveals fragments of photographs or video, then lets them fade back into the dark.

The simulation starts in **Auto** with the first photograph and **N3 deep sleep**, a 20-second pulse. Press **0** to watch the plasma alone.

## Install and run

Use Python 3.10 or later and a desktop with OpenGL 3.3 core support. The project has been tested on an Apple M1 with Python 3.13 at 1680 × 1050.

```bash
git clone git@github.com:pkroliszewski/hypnagogi.git
cd hypnagogi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python hypnagogi.py
```

On Windows with Git Bash, activate the environment with `source .venv/Scripts/activate`. If you are updating an existing installation, rerun the dependency installation step to install ModernGL. Keep [plasma.frag](plasma.frag) alongside [hypnagogi.py](hypnagogi.py).

The first launch at a new display size takes longer while NumPy builds six noise maps. Subsequent launches reuse the local `.noise_cache/` directory.

## Controls

| Key | Action |
| --- | --- |
| **A** | Toggle Auto. Turning it off keeps the current photograph. Turning it on from video or plasma alone starts with photo 1. |
| **0** | Show plasma alone. |
| **1–4** | Select one photograph. |
| **5** | Play the looping video in slow motion. |
| **Space** | Cycle through pulse modes without restarting the current pulse. |
| **Esc** | Exit fullscreen and close the simulation. |

Any number key turns Auto off. The bottom of the screen shows the active source and Auto status. The top shows frame rate, pulse mode and seconds per cycle.

## Pulse modes

Each mode uses a smooth sinusoidal pulse at a fixed tempo. The names are artistic references to EEG rhythms. The animation slows the chosen reference rates by a factor of 30 and does not measure or predict sleep stages.

| On-screen label | Mode | Seconds per cycle |
| --- | --- | ---: |
| Czuwanie | Relaxed wakefulness | 3 |
| N1 Zasypianie | Falling asleep | 5 |
| N2 Lekki sen | Light sleep | 6 |
| N3 Głęboki sen | Deep sleep (default) | 20 |
| REM | REM sleep | 4.3 |

Space advances down the table and wraps from REM to wakefulness.

## What changed

### Motion and light

- Two scales of plasma rotate together around the screen center at 2° per second. The shader combines the brighter values from both scales. Photographs, video and controls stay upright.
- Stronger inward waves have uneven crests. Coarse noise bends the wavefront, while fine noise breaks it into brighter and darker patches.
- The five steady pulse modes replace the accelerating shimmer. Only the pulsating layer reveals memories. A bright wave can cross the screen while the photograph stays hidden.

### Photographs and video

> **Bring your own memories.** Replace the sample photographs and `memories/clip3.mp4` with your own photos and video, or use media you have permission to share.

The four sample photographs come from HDQWalls. One example is [Gunpowder Falls River in Maryland](https://hdqwalls.com/wallpaper/1680x1050/gunpowder-falls-river-in-maryland). The sample video was found online, and its original source is unknown. The licenses for these media files have not been verified.

- Auto cycles through **1 → 2 → 3 → 4 → 1**. It switches once during each dark interval, when the photograph has completely faded. Video remains a manual choice.
- The four bundled PNGs are now 1680 × 1050. To use your own, replace `memories/1.png` through `memories/4.png` and restart. Images load at their original resolution. The shader preserves proportions and crops centrally to fill the screen. Matching the display size gives a one-to-one pixel mapping.
- OpenCV opens `memories/clip3.mp4` only when you press **5**. It advances one video frame every four rendered frames and loops. If the clip cannot open, the current source stays selected and the menu shows **5 N/A**.
- Both photographs and video retain some original color. The default `MEMORY_TINT` blends 60% blue-tinted luminance with 40% original RGB. `MEMORY_START` and `MEMORY_FULL` set the pulse levels where the image starts to appear and becomes fully visible.

### Fullscreen rendering and cache

- Pygame opens the main display at its desktop resolution. ModernGL runs the plasma, waves, rotation and memory blending on the GPU, replacing the previous 341 × 341 CPU render. The frame rate target is 60 FPS.
- NumPy generates the noise maps in batches. Each resolution and octave count has its own cache folder. `WORLD_SIZE` controls the sampling scale of the noise and leaves photo resolution unchanged.
- Replacing media requires no cache rebuild. If you edit noise seeds, sampling frequencies or `WORLD_SIZE`, remove the corresponding cache folder before restarting.

## License

The [MIT license](LICENSE) covers the project code. It does not grant rights to the bundled photographs or video.
