# Drone Loop Extractor

A command-line tool (Python / librosa) that finds stable drone segments in an audio file and extracts seamlessly loopable clips — without BPM detection.

Designed for ambient, textural, and drone music. Developed for use in the [OBE project](https://obesound.weebly.com).

---

## Features

- **BPM-free analysis** — works on sustained tones, pads, field recordings, textures
- **Frequency band targeting** — analyse only the band that matters: `ultrabass / bass / mid / high`
- **FFT bin masking** — STFT-based band isolation (avoids unstable Butterworth filters at high sample rates)
- **Transient gating** — clicks, hits, and percussive events act as hard gates, splitting drone regions cleanly
- **Cross-correlation loop matching** — finds the start/end pair with the smoothest join
- **Multiple loop extraction** — `--all-loops` exports every candidate ranked by stability score
- **Short loop support** — minimum duration down to ~100ms
- **Format output** — WAV or MP3

---

## Dependencies

```bash
pip install librosa soundfile numpy scipy
# For MP3 output:
sudo apt-get install ffmpeg
```

---

## Usage

```bash
# Basic — extract best loop
python droneLooper.py pad.mp3 loop.wav

# Extract all candidate loops to a folder
python droneLooper.py ambient.mp3 loops/ --all-loops

# Target bass frequencies only, output MP3
python droneLooper.py hum.mp3 loop.mp3 --tone bass --format mp3

# Restrict analysis to seconds 10–60, target 8s loop
python droneLooper.py texture.wav loop.wav --ini 10 --fin 60 --target-duration 8

# Short loops (100ms–1s)
python droneLooper.py tone.mp3 loop.wav --minlooplen 0.1 --maxlooplen 1.0

# Relax stability threshold, extract 15 candidates
python droneLooper.py big.mp3 out/ --all-loops --stability 0.3 --candidates 15
```

---

## Tone bands

| Name | Frequency range |
|---|---|
| `ultrabass` | 20 – 80 Hz |
| `bass` | 80 – 300 Hz |
| `mid` | 300 – 3000 Hz |
| `high` | 3000 – 16000 Hz |

Default: full spectrum.

---

## How it works

1. Load audio and optionally restrict to a time interval
2. Compute STFT; zero out bins outside the target frequency band
3. Score each frame for spectral stability (variance of band energy over time)
4. Apply transient gate: frames with strong onset energy score zero
5. Find the longest high-stability region
6. Within that region, search for the loop point pair with minimum cross-correlation distance (smoothest join)
7. Extract and export

---

## Versions

| File | Description |
|---|---|
| `droneLooper.py` | Current version — FFT band masking, transient gating, short loop support |
| `droneLooper_v0.3.py` | Previous stable version |
| `droneLooper_v0.2.py` | Earlier iteration |
| `droneLooper_v0.py` | Initial prototype |

---

## License

MIT
