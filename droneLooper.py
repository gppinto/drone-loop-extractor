#!/usr/bin/env python3
"""
Drone Sound Detector & Loop Extractor
======================================
Finds continuous, stable drone segments in audio and extracts seamlessly
loopable clips. No BPM detection.

Run with -h for full help.
"""

import argparse
import sys
import os
import subprocess
import tempfile
import numpy as np
import librosa
import soundfile as sf
from scipy.signal import correlate


TONE_BANDS = {
    'ultrabass': (20,    80),
    'bass':      (80,   300),
    'mid':       (300,  3000),
    'high':      (3000, 16000),
}


def load_audio(audio_path, ini=None, fin=None):
    print(f"Loading: {audio_path}")
    y_full, sr = librosa.load(audio_path, sr=None, mono=True)
    total_duration = len(y_full) / sr
    print(f"  Duration: {total_duration:.2f}s | Sample rate: {sr}Hz")

    ini = max(0.0, ini) if ini is not None else 0.0
    fin = min(total_duration, fin) if fin is not None else total_duration

    if ini >= fin:
        raise ValueError(f"ini ({ini:.2f}s) must be less than fin ({fin:.2f}s)")
    if ini > 0 or fin < total_duration:
        print(f"  Search interval: {ini:.2f}s -> {fin:.2f}s")

    y = y_full[int(ini * sr):int(fin * sr)]
    return y, sr, ini


def compute_drone_score(y, sr, tone=None,
                        frame_length=2048, hop_length=512,
                        onset_gate=0.40):
    stft_full = np.abs(librosa.stft(y, n_fft=frame_length, hop_length=hop_length))
    freqs     = librosa.fft_frequencies(sr=sr, n_fft=frame_length)

    if tone:
        low_hz, high_hz = TONE_BANDS[tone]
        band_mask = (freqs >= low_hz) & (freqs <= high_hz)
        n_active  = band_mask.sum()
        if n_active == 0:
            raise ValueError(
                f"No FFT bins in {low_hz}-{high_hz}Hz at sr={sr}. "
                f"Try increasing frame_length."
            )
        print(f"  Band {tone.upper()} ({low_hz}-{high_hz}Hz): "
              f"{n_active}/{len(freqs)} active FFT bins")
        stft = stft_full[band_mask, :]
    else:
        stft = stft_full

    power      = stft ** 2
    rms        = np.sqrt(power.mean(axis=0) + 1e-12)
    rms_smooth = np.convolve(rms, np.ones(7) / 7, mode='same')
    rms_var    = np.abs(rms - rms_smooth) / (rms_smooth + 1e-8)
    rms_stability = 1.0 - np.clip(rms_var * 5, 0, 1)

    stft_norm      = stft / (stft.sum(axis=0, keepdims=True) + 1e-8)
    flux           = np.concatenate(
        [[0], np.sum(np.diff(stft_norm, axis=1) ** 2, axis=0)]
    )
    flux_norm      = flux / (flux.max() + 1e-8)
    flux_stability = 1.0 - np.clip(flux_norm * 3, 0, 1)

    onset_env  = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    onset_norm = onset_env / (onset_env.max() + 1e-8)

    n = min(len(rms_stability), len(flux_stability), len(onset_norm))
    rms_stability  = rms_stability[:n]
    flux_stability = flux_stability[:n]
    onset_norm     = onset_norm[:n]

    scores = 0.50 * rms_stability + 0.50 * flux_stability

    transient_frames = onset_norm > onset_gate
    scores[transient_frames] = 0.0

    n_transient = transient_frames.sum()
    if n_transient > 0:
        print(f"  Hard-gated {n_transient} transient frames "
              f"({n_transient * hop_length / sr:.2f}s total) "
              f"with onset > {onset_gate:.2f}")

    times = librosa.frames_to_time(np.arange(n), sr=sr, hop_length=hop_length)
    return scores, times, transient_frames


def find_drone_candidates(scores, times, sr,
                          stability_threshold=0.50,
                          min_duration=0.1,
                          max_candidates=20):
    in_region  = scores >= stability_threshold
    candidates = []

    i = 0
    while i < len(in_region):
        if in_region[i]:
            j = i
            while j < len(in_region) and in_region[j]:
                j += 1
            t_end    = times[min(j - 1, len(times) - 1)]
            duration = t_end - times[i]
            if duration >= min_duration:
                candidates.append({
                    'start_time':  times[i],
                    'end_time':    t_end,
                    'duration':    duration,
                    'mean_score':  np.mean(scores[i:j]),
                    'frame_start': i,
                    'frame_end':   j,
                })
            i = j
        else:
            i += 1

    candidates.sort(
        key=lambda c: c['mean_score'] * np.log1p(c['duration']),
        reverse=True
    )
    total_found = len(candidates)
    capped      = candidates[:max_candidates]

    if total_found > max_candidates:
        print(f"\n  ⚠  WARNING: {total_found} drone regions found but output "
              f"capped at --candidates {max_candidates}.")
        print(f"     Run with --candidates {total_found} to get all of them.\n")
    else:
        print(f"  Total qualifying regions found: {total_found}")

    return capped


def find_best_loop_end(y, sr, start_sample, min_loop_samples, max_loop_samples,
                       match_window_ms=80):
    match_window = int(sr * match_window_ms / 1000)
    match_window = min(match_window, max(min_loop_samples // 2, 32))
    match_window = max(match_window, 16)

    reference = y[start_sample:start_sample + match_window]
    if len(reference) < 16:
        return start_sample + min_loop_samples

    best_score = -np.inf
    best_end   = start_sample + min_loop_samples

    search_start = start_sample + min_loop_samples
    search_end   = min(start_sample + max_loop_samples, len(y) - match_window)

    if search_start >= search_end:
        return best_end

    loop_dur_s = (max_loop_samples - min_loop_samples) / sr
    step = max(1, int(sr * (0.005 if loop_dur_s < 2.0 else 0.010)))

    for candidate_end in range(search_start, search_end, step):
        w0 = candidate_end - match_window // 2
        w1 = w0 + match_window
        if w1 > len(y):
            break
        seg   = y[w0:w1][:len(reference)]
        if len(seg) < len(reference):
            continue
        denom = np.linalg.norm(reference) * np.linalg.norm(seg) + 1e-8
        score = float(np.max(correlate(seg, reference, mode='valid'))) / denom
        if score > best_score:
            best_score = score
            best_end   = candidate_end

    print(f"    Cross-correlation score: {best_score:.4f}")
    return best_end


def apply_loop_crossfade(loop, sr, crossfade_ms=200):
    cf = min(int(sr * crossfade_ms / 1000), len(loop) // 4)
    if cf < 2:
        return loop
    fade_out = np.linspace(1.0, 0.0, cf)
    fade_in  = np.linspace(0.0, 1.0, cf)
    tail = loop[-cf:] * fade_out
    loop = loop.copy()
    loop[:cf] = loop[:cf] * fade_in + tail
    return loop[:-cf]


def snap_to_zero_crossing(y, sample, search_samples=512):
    lo = max(0, sample - search_samples)
    hi = min(len(y), sample + search_samples)
    zc = np.where(np.diff(np.sign(y[lo:hi])))[0]
    if len(zc) == 0:
        return sample
    closest = zc[np.argmin(np.abs(zc - (sample - lo)))]
    return lo + int(closest)


def save_audio(loop, sr, output_path, fmt='wav'):
    if fmt == 'mp3':
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_path = tmp.name
        try:
            sf.write(tmp_path, loop, sr)
            result = subprocess.run(
                ['ffmpeg', '-y', '-i', tmp_path,
                 '-codec:a', 'libmp3lame', '-qscale:a', '2', output_path],
                capture_output=True, text=True
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg failed: {result.stderr}\n"
                    "Install with: sudo apt install ffmpeg"
                )
        finally:
            os.unlink(tmp_path)
    else:
        sf.write(output_path, loop, sr)


def make_output_path(output_arg, index=None, fmt='wav', all_loops=False):
    ext = f'.{fmt}'
    if all_loops:
        os.makedirs(output_arg, exist_ok=True)
        return os.path.join(output_arg, f'drone_{index:03d}{ext}')
    else:
        base, _ = os.path.splitext(output_arg)
        return base + ext


def create_drone_loops(audio_path, output_arg,
                       ini=None, fin=None,
                       minlooplen=None, maxlooplen=None,
                       target_duration=None,
                       stability=0.50,
                       onset_gate=0.40,
                       crossfade_ms=200,
                       candidates=10,
                       tone=None,
                       all_loops=False,
                       fmt='wav'):

    y, sr, offset_sec = load_audio(audio_path, ini, fin)

    print("\nScoring audio for drone characteristics...")
    scores, times, transient_frames = compute_drone_score(
        y, sr, tone=tone, onset_gate=onset_gate
    )

    max_s  = np.max(scores)
    mean_s = np.mean(scores)
    print(f"  Score stats — mean: {mean_s:.3f} | max: {max_s:.3f} | "
          f"frames >= {stability:.2f}: "
          f"{(scores >= stability).sum()} / {len(scores)}")

    min_detect = max(minlooplen or 0.1, 0.1)

    drone_candidates = find_drone_candidates(
        scores, times, sr,
        stability_threshold=stability,
        min_duration=min_detect,
        max_candidates=candidates,
    )

    if not drone_candidates:
        for try_thresh in [0.4, 0.3, 0.2, 0.1]:
            if try_thresh >= stability:
                continue
            trial = find_drone_candidates(
                scores, times, sr,
                stability_threshold=try_thresh,
                min_duration=min_detect,
                max_candidates=1,
            )
            if trial:
                print(f"\nNo drone regions found at --stability {stability:.2f}.")
                print(f"Hint: max score in file is {max_s:.3f}. "
                      f"Try --stability {try_thresh:.1f} to get results.")
                sys.exit(1)
        print(f"\nNo drone regions found at all. "
              f"Try lower --stability or wider search interval.")
        sys.exit(1)

    print(f"\nFound {len(drone_candidates)} drone candidate(s) "
          f"at stability >= {stability:.2f}:")
    for idx, c in enumerate(drone_candidates):
        print(f"  [{idx+1:2d}] {offset_sec+c['start_time']:7.2f}s -> "
              f"{offset_sec+c['end_time']:7.2f}s  "
              f"({c['duration']:.2f}s, score={c['mean_score']:.3f})")

    to_process = drone_candidates if all_loops else [drone_candidates[0]]

    def loop_bounds(dur):
        mn = max(int((minlooplen or 0.1) * sr), 16)
        if target_duration:
            mx = min(int((maxlooplen or target_duration * 1.5) * sr), int(dur * sr))
        else:
            mx = min(int((maxlooplen or dur) * sr), int(dur * sr))
        return (mn, max(mx, mn + 16))

    saved = []
    for idx, cand in enumerate(to_process, start=1):
        print(f"\n{'─'*50}")
        label = f"[{idx}/{len(to_process)}]" if all_loops else "[best]"
        print(f"  {label} {offset_sec+cand['start_time']:.2f}s -> "
              f"{offset_sec+cand['end_time']:.2f}s  ({cand['duration']:.2f}s)")

        start_samp = snap_to_zero_crossing(y, int(cand['start_time'] * sr))
        mn, mx     = loop_bounds(cand['duration'])

        end_samp = find_best_loop_end(y, sr, start_samp, mn, mx)
        end_samp = snap_to_zero_crossing(y, end_samp)

        if end_samp <= start_samp:
            end_samp = start_samp + mn

        loop_raw = y[start_samp:end_samp]
        if len(loop_raw) == 0:
            print("    Skipping — empty segment.")
            continue

        cf_ms = min(crossfade_ms, int(len(loop_raw) / sr * 1000 / 4))
        loop  = apply_loop_crossfade(loop_raw, sr, crossfade_ms=cf_ms)

        out_path = make_output_path(output_arg, index=idx, fmt=fmt,
                                    all_loops=all_loops)
        save_audio(loop, sr, out_path, fmt=fmt)

        print(f"    Start:    {offset_sec + start_samp/sr:.3f}s")
        print(f"    End:      {offset_sec + end_samp/sr:.3f}s")
        print(f"    Duration: {len(loop)/sr:.3f}s")
        print(f"    Saved:    {out_path}")
        saved.append(out_path)

    print(f"\n{'='*50}")
    print(f"Done. {len(saved)} loop(s) saved.")
    if all_loops:
        print(f"Output folder: {output_arg}/")
    return saved


def main():
    parser = argparse.ArgumentParser(
        prog='drone_looper.py',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="""
╔══════════════════════════════════════════════════════════════╗
║            DRONE SOUND DETECTOR & LOOP EXTRACTOR            ║
╚══════════════════════════════════════════════════════════════╝

Scans an audio file for continuous, stable "drone" sounds —
engine hums, machinery noise, synth pads, wind, room tone —
and extracts them as perfectly loopable clips.

HOW IT WORKS (briefly):
  1. The file is analysed frame-by-frame. Each frame gets a score
     from 0.0 to 1.0 based on how stable its amplitude and
     frequency content are over time.
  2. Frames above a sudden-noise threshold (onset gate) are forced
     to score 0, splitting drone regions at impact points.
  3. Contiguous frames that all score above the stability threshold
     become drone "candidates".
  4. For each candidate, the tool finds the loop end point that
     best matches the loop start (cross-correlation), then blends
     the seam with a crossfade for a seamless loop.
""",
        epilog="""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PARAMETER GUIDE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

--stability  (default: 0.50)

  The minimum quality score [0.0 to 1.0] a segment of audio
  must have to be considered a drone region. The score measures
  how stable the amplitude and frequency content are over time.

  Think of it as: "how boring/flat must the sound be to qualify?"

    0.1 - 0.3  Very permissive. Catches almost anything with
                some continuity. Good for noisy recordings,
                machinery with lots of variation, field recordings.

    0.4 - 0.6  Balanced (0.5 is the default). Works well for
                most real-world drone sounds.

    0.7 - 0.9  Strict. Only very clean, steady sounds qualify.
                Use for pure synth tones, clean room hum, studio pads.

  TIP: When you run the tool, it always prints:
       "Score stats — mean: X.XXX | max: X.XXX"
       Set --stability just below the max score to get results.
       Example: max is 0.63 → try --stability 0.55

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

--onset-gate  (default: 0.40)

  Controls how sensitive the tool is to sudden sounds (impacts,
  hammers, clicks, beats). Any audio frame where the sudden-sound
  detector fires above this threshold is HARD REJECTED — it scores
  0 and acts as a wall that splits drone regions apart.

  Think of it as: "how loud must a hit be before it breaks the drone?"

    0.1 - 0.2  Very sensitive. Even light transients split the region.
                Result: many short drone fragments.
                Use when you want only the cleanest gaps between hits.

    0.3 - 0.5  Balanced (0.4 is default). Catches hammering, claps,
                clear impacts. Ignores very faint noise floor variations.

    0.6 - 0.9  Permissive. Only very loud hits split a region.
                Use when the drone itself has some internal variation
                you don't want to split.

  IMPORTANT: lower onset-gate = MORE candidates but SHORTER ones,
  because more split points are inserted. This is expected behaviour.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

--tone  (choices: ultrabass, bass, mid, high)

  Focus the drone analysis on a specific frequency band.
  The EXPORTED audio always contains the full original sound —
  this only affects which frequencies are used to DECIDE whether
  a segment is drone-like.

  Use this when a drone exists in one band but the rest of the
  spectrum is too noisy or rhythmic (e.g. a tractor has a bass
  engine hum but also rattling metal in the high frequencies).

    ultrabass   20–80 Hz    Sub-bass rumble, felt more than heard.
                             Infrasound, subwoofer content.
    bass        80–300 Hz   Engine body, warmth, fundamental hum.
                             Most machinery drones live here.
    mid         300–3000 Hz Presence, mid-range machinery tone,
                             voice-like resonances.
    high        3000–16kHz  Air, hiss, shimmer, tape noise.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

--candidates  (default: 10)

  How many drone regions to find and rank. The tool finds ALL
  qualifying regions and keeps the best N by quality × length.

  Without --all-loops: only candidate #1 is exported. The rest
  are just printed so you can see what else was found.

  With --all-loops: ALL candidates are exported as separate files
  into the output folder (drone_001.mp3, drone_002.mp3, ...).

  Raise to 20–30 for long files where you want to harvest
  everything. Lower to 3–5 if you only care about the best ones.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

--all-loops

  Without this flag: only the single best drone region is exported.
  With this flag: every candidate is exported as a numbered file.
  The output argument becomes a folder name (created if needed).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

--minlooplen / --maxlooplen  (seconds)

  Constrain the length of extracted loops.
  Default minimum is 0.1s (100ms) — short loops are fine if the
  sound is perfectly cyclic (motor rotation, resonant tone, etc).
  Example: --minlooplen 0.5 --maxlooplen 8

--target-duration  (seconds)

  Hint for how long you want the output loop to be.
  The tool finds the loop end point closest to this duration
  that also has the best waveform match to the start point.
  It is best-effort — the actual length may differ slightly.

--crossfade  (milliseconds, default: 200)

  Length of the crossfade applied at the loop seam to ensure
  the end blends seamlessly into the beginning.
  100–400ms is typical. For very short loops (<500ms) the
  crossfade is automatically reduced to fit.

--ini / --fin  (seconds)

  Restrict the search to a time interval in the file.
  Strongly recommended for long files — narrows processing time
  and avoids finding drone regions in the wrong part of the song.
  Example: --ini 30 --fin 120

--format  (wav or mp3, default: wav)

  Output file format. mp3 requires ffmpeg to be installed:
    sudo apt install ffmpeg

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPICAL WORKFLOW
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Step 1 — First run, discover what's in the file:
    python drone_looper.py input.mp3 test.wav
    → Read the printed score stats to calibrate --stability

  Step 2 — Narrow to interesting section, pick tone band:
    python drone_looper.py input.mp3 test.wav --ini 30 --fin 120 --tone bass

  Step 3 — Extract all loops and audition them:
    python drone_looper.py input.mp3 loops/ --all-loops --tone bass \\
      --stability 0.4 --onset-gate 0.35 --format mp3 --candidates 20

  Step 4 — Fine-tune one specific region:
    python drone_looper.py input.mp3 final.mp3 --ini 45 --fin 78 \\
      --tone bass --target-duration 6 --crossfade 300 --format mp3

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    )

    parser.add_argument('input',  help='Input audio file (mp3, wav, flac, ogg, etc.)')
    parser.add_argument('output', help='Output file path, or folder name if using --all-loops')

    parser.add_argument('-i', '--ini',  type=float, default=None,
                        metavar='SECONDS',
                        help='Start of the search interval in seconds (default: start of file)')
    parser.add_argument('-f', '--fin',  type=float, default=None,
                        metavar='SECONDS',
                        help='End of the search interval in seconds (default: end of file)')

    parser.add_argument('--minlooplen', type=float, default=None,
                        metavar='SECONDS',
                        help='Minimum loop length in seconds (default: 0.1)')
    parser.add_argument('--maxlooplen', type=float, default=None,
                        metavar='SECONDS',
                        help='Maximum loop length in seconds (default: full candidate length)')
    parser.add_argument('--target-duration', type=float, default=None,
                        metavar='SECONDS',
                        help='Desired loop length in seconds — best-effort hint')

    parser.add_argument('--stability', type=float, default=0.50,
                        metavar='0.0-1.0',
                        help='Min drone quality score threshold (default: 0.50). '
                             'Higher = stricter. See -h for full explanation.')
    parser.add_argument('--onset-gate', type=float, default=0.40,
                        metavar='0.0-1.0',
                        help='Transient rejection sensitivity (default: 0.40). '
                             'Lower = more aggressive splitting at impacts. See -h.')
    parser.add_argument('--crossfade', type=int, default=200,
                        metavar='MS',
                        help='Crossfade at loop seam in milliseconds (default: 200)')
    parser.add_argument('--candidates', type=int, default=10,
                        metavar='N',
                        help='Max number of drone regions to export (default: 10). '
                             'If the tool warns that more regions were found, '
                             'raise this number (e.g. --candidates 50). '
                             'All found regions are exported when using --all-loops.')
    parser.add_argument('--tone', choices=list(TONE_BANDS.keys()), default=None,
                        help='Focus analysis on a frequency band: '
                             'ultrabass (20-80Hz), bass (80-300Hz), '
                             'mid (300-3kHz), high (3-16kHz)')
    parser.add_argument('--all-loops', action='store_true',
                        help='Export every candidate found, not just the best one. '
                             'Output argument becomes a folder.')
    parser.add_argument('--format', choices=['wav', 'mp3'], default='wav',
                        dest='fmt',
                        help='Output format: wav (default) or mp3 (requires ffmpeg)')

    args = parser.parse_args()

    if not (0.0 <= args.stability <= 1.0):
        print("Error: --stability must be between 0.0 and 1.0", file=sys.stderr)
        sys.exit(1)
    if not (0.0 <= args.onset_gate <= 1.0):
        print("Error: --onset-gate must be between 0.0 and 1.0", file=sys.stderr)
        sys.exit(1)

    try:
        create_drone_loops(
            audio_path=args.input,
            output_arg=args.output,
            ini=args.ini,
            fin=args.fin,
            minlooplen=args.minlooplen,
            maxlooplen=args.maxlooplen,
            target_duration=args.target_duration,
            stability=args.stability,
            onset_gate=args.onset_gate,
            crossfade_ms=args.crossfade,
            candidates=args.candidates,
            tone=args.tone,
            all_loops=args.all_loops,
            fmt=args.fmt,
        )
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
