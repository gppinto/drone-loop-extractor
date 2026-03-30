#!/usr/bin/env python3
"""
Drone Sound Detector & Loop Extractor
======================================
Finds continuous, stable drone segments in audio and extracts a seamlessly
loopable clip. No BPM detection — designed for pads, textures, ambient tones,
sustained notes, and any non-rhythmic continuous sound.

Algorithm:
  1. Load audio within optional [ini, fin] search interval
  2. Compute per-frame: RMS energy, spectral flux, spectral centroid variance
  3. Score each frame: low variance + low flux = high drone score
  4. Find longest high-score contiguous regions (drone candidates)
  5. Within the best candidate, find the optimal loop start/end using
     cross-correlation — the end window that best matches the start window
  6. Apply crossfade at the seam for a perfectly seamless loop
  7. Export

Examples:
  python drone_looper.py pad.mp3 loop.wav
  python drone_looper.py texture.wav loop.wav --ini 10 --fin 60
  python drone_looper.py ambient.mp3 loop.wav --target-duration 8 --crossfade 300
  python drone_looper.py synth.wav loop.wav --stability 0.5 --candidates 5
  python drone_looper.py tone.mp3 loop.wav --ini 5 --fin 40 --minlooplen 4 --maxlooplen 12
"""

import argparse
import sys
import numpy as np
import librosa
import soundfile as sf
from scipy.signal import correlate


# ─────────────────────────────────────────────
# STEP 1: Load audio
# ─────────────────────────────────────────────

def load_audio(audio_path, ini=None, fin=None):
    """Load audio file, optionally restricted to [ini, fin] seconds."""
    print(f"Loading: {audio_path}")
    y_full, sr = librosa.load(audio_path, sr=None, mono=True)
    total_duration = len(y_full) / sr
    print(f"  Duration: {total_duration:.2f}s | Sample rate: {sr}Hz")

    ini = max(0.0, ini) if ini is not None else 0.0
    fin = min(total_duration, fin) if fin is not None else total_duration

    if ini >= fin:
        raise ValueError(f"ini ({ini:.2f}s) must be less than fin ({fin:.2f}s)")

    if ini > 0 or fin < total_duration:
        print(f"  Search interval: {ini:.2f}s → {fin:.2f}s")

    start_sample = int(ini * sr)
    end_sample = int(fin * sr)
    y = y_full[start_sample:end_sample]

    return y, sr, ini  # ini = absolute offset in seconds


# ─────────────────────────────────────────────
# STEP 2: Drone scoring
# ─────────────────────────────────────────────

def compute_drone_score(y, sr, frame_length=2048, hop_length=512):
    """
    Score each frame 0.0–1.0 for drone-likeness.
    High score = stable amplitude, little spectral change, no transients.

    Returns:
        scores: array of per-frame scores
        times:  array of frame times in seconds (relative to y)
    """
    # ── RMS energy per frame ──────────────────────────────────────────────
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]

    # Normalised RMS variance over a sliding window (lower = more stable)
    rms_smooth = np.convolve(rms, np.ones(5)/5, mode='same')
    rms_var = np.abs(rms - rms_smooth) / (rms_smooth + 1e-8)
    rms_stability = 1.0 - np.clip(rms_var * 5, 0, 1)

    # ── Spectral flux (frame-to-frame spectral change) ────────────────────
    stft = np.abs(librosa.stft(y, n_fft=frame_length, hop_length=hop_length))
    # Normalise each frame
    stft_norm = stft / (stft.sum(axis=0, keepdims=True) + 1e-8)
    flux = np.concatenate([[0], np.sum(np.diff(stft_norm, axis=1)**2, axis=0)])
    flux_norm = flux / (flux.max() + 1e-8)
    flux_stability = 1.0 - np.clip(flux_norm * 3, 0, 1)

    # ── Onset strength (penalise transients) ─────────────────────────────
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    onset_norm = onset_env / (onset_env.max() + 1e-8)
    onset_penalty = 1.0 - np.clip(onset_norm * 2, 0, 1)

    # ── Align lengths (STFT may add an extra frame) ───────────────────────
    n = min(len(rms_stability), len(flux_stability), len(onset_penalty))
    rms_stability = rms_stability[:n]
    flux_stability = flux_stability[:n]
    onset_penalty  = onset_penalty[:n]

    # ── Combined score (weighted) ─────────────────────────────────────────
    scores = (
        0.40 * rms_stability +
        0.40 * flux_stability +
        0.20 * onset_penalty
    )

    times = librosa.frames_to_time(np.arange(n), sr=sr, hop_length=hop_length)
    return scores, times


# ─────────────────────────────────────────────
# STEP 3: Find drone candidates
# ─────────────────────────────────────────────

def find_drone_candidates(scores, times, sr,
                          stability_threshold=0.5,
                          min_duration=2.0,
                          max_candidates=5):
    """
    Find contiguous regions where drone score >= stability_threshold,
    long enough to be usable. Returns top candidates sorted by quality.

    Returns list of dicts: {start_time, end_time, duration, mean_score}
    """
    in_region = scores >= stability_threshold
    candidates = []

    i = 0
    while i < len(in_region):
        if in_region[i]:
            j = i
            while j < len(in_region) and in_region[j]:
                j += 1
            duration = times[j-1] - times[i] if j > i else 0
            if duration >= min_duration:
                candidates.append({
                    'start_time': times[i],
                    'end_time':   times[j-1],
                    'duration':   duration,
                    'mean_score': np.mean(scores[i:j]),
                    'frame_start': i,
                    'frame_end':   j,
                })
            i = j
        else:
            i += 1

    if not candidates:
        return []

    # Sort by mean score × duration (quality × length)
    candidates.sort(key=lambda c: c['mean_score'] * np.log1p(c['duration']), reverse=True)
    return candidates[:max_candidates]


# ─────────────────────────────────────────────
# STEP 4: Find the best loop end via cross-correlation
# ─────────────────────────────────────────────

def find_best_loop_end(y, sr, start_sample, min_loop_samples, max_loop_samples,
                       match_window_ms=80):
    """
    Starting from start_sample, find the end point whose surrounding audio
    best matches the audio at start_sample — using cross-correlation.
    This ensures the loop seam sounds continuous.

    Returns end_sample (absolute index in y).
    """
    match_window = int(sr * match_window_ms / 1000)

    # Reference: the window just after start_sample
    ref_start = start_sample
    ref_end   = min(ref_start + match_window, len(y))
    reference = y[ref_start:ref_end]

    if len(reference) < 64:
        # Fallback: just use min_loop_samples
        return start_sample + min_loop_samples

    best_score  = -np.inf
    best_end    = start_sample + min_loop_samples

    search_start = start_sample + min_loop_samples
    search_end   = min(start_sample + max_loop_samples, len(y) - match_window)

    # Search every ~10ms for efficiency
    step = max(1, int(sr * 0.010))

    for candidate_end in range(search_start, search_end, step):
        window_start = candidate_end - match_window // 2
        window_end   = candidate_end + match_window // 2
        if window_end > len(y):
            break
        candidate_window = y[window_start:window_end]

        if len(candidate_window) < len(reference):
            continue

        # Normalised cross-correlation peak
        corr = correlate(candidate_window[:len(reference)], reference, mode='valid')
        score = float(np.max(corr)) / (
            np.linalg.norm(reference) * np.linalg.norm(candidate_window[:len(reference)]) + 1e-8
        )

        if score > best_score:
            best_score = score
            best_end   = candidate_end

    print(f"  Best loop end cross-correlation score: {best_score:.4f}")
    return best_end


# ─────────────────────────────────────────────
# STEP 5: Apply crossfade for seamless looping
# ─────────────────────────────────────────────

def apply_loop_crossfade(loop, sr, crossfade_ms=200):
    """
    Blend the end of the loop into its beginning so that when it loops
    back, the transition is inaudible.

    Method: take the last `crossfade_ms` of audio, mix it into the
    first `crossfade_ms` (fade out end → fade in start simultaneously),
    then trim the tail.
    """
    cf_samples = min(int(sr * crossfade_ms / 1000), len(loop) // 4)
    if cf_samples < 2:
        return loop

    fade_out = np.linspace(1.0, 0.0, cf_samples)
    fade_in  = np.linspace(0.0, 1.0, cf_samples)

    tail  = loop[-cf_samples:] * fade_out
    loop  = loop.copy()
    loop[:cf_samples] = loop[:cf_samples] * fade_in + tail

    # Trim the tail that was merged into the head
    return loop[:-cf_samples]


# ─────────────────────────────────────────────
# STEP 6: Zero-crossing snap
# ─────────────────────────────────────────────

def snap_to_zero_crossing(y, sample, search_samples=512):
    """Snap sample index to the nearest zero crossing."""
    lo = max(0, sample - search_samples)
    hi = min(len(y), sample + search_samples)
    segment = y[lo:hi]
    zc = np.where(np.diff(np.sign(segment)))[0]
    if len(zc) == 0:
        return sample
    target = sample - lo
    closest = zc[np.argmin(np.abs(zc - target))]
    return lo + int(closest)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def create_drone_loop(audio_path, output_path,
                      ini=None, fin=None,
                      minlooplen=None, maxlooplen=None,
                      target_duration=None,
                      stability=0.50,
                      flux_threshold=0.5,
                      crossfade_ms=200,
                      candidates=3):
    """
    Full pipeline: detect drone segments → find best loop points → export.
    """

    # ── Load ──────────────────────────────────────────────────────────────
    y, sr, offset_sec = load_audio(audio_path, ini, fin)

    # ── Score frames ──────────────────────────────────────────────────────
    print("\nScoring audio for drone characteristics...")
    scores, times = compute_drone_score(y, sr)
    print(f"  Mean score: {np.mean(scores):.3f} | Max: {np.max(scores):.3f}")

    # ── Find candidates ───────────────────────────────────────────────────
    min_dur = minlooplen if minlooplen else 2.0
    drone_candidates = find_drone_candidates(
        scores, times, sr,
        stability_threshold=stability,
        min_duration=min_dur,
        max_candidates=candidates,
    )

    if not drone_candidates:
        # Relax threshold and try again
        print(f"\nNo candidates at stability={stability:.2f}. Relaxing threshold to 0.25...")
        drone_candidates = find_drone_candidates(
            scores, times, sr,
            stability_threshold=0.25,
            min_duration=min_dur,
            max_candidates=candidates,
        )
        if not drone_candidates:
            raise RuntimeError(
                "No drone regions found. Try a different [ini,fin] interval, "
                "or lower --stability further."
            )

    print(f"\nFound {len(drone_candidates)} drone candidate(s):")
    for idx, c in enumerate(drone_candidates):
        abs_start = offset_sec + c['start_time']
        abs_end   = offset_sec + c['end_time']
        print(f"  [{idx+1}] {abs_start:.2f}s → {abs_end:.2f}s  "
              f"({c['duration']:.2f}s, score={c['mean_score']:.3f})")

    # ── Pick best candidate ───────────────────────────────────────────────
    best = drone_candidates[0]
    print(f"\nUsing candidate [1]: {offset_sec+best['start_time']:.2f}s → "
          f"{offset_sec+best['end_time']:.2f}s")

    # ── Determine loop length bounds ──────────────────────────────────────
    candidate_samples = int(best['duration'] * sr)

    if target_duration:
        want = int(target_duration * sr)
        min_loop = max(int((minlooplen or target_duration * 0.5) * sr), sr)
        max_loop = min(int((maxlooplen or target_duration * 1.5) * sr), candidate_samples)
    else:
        min_loop = max(int((minlooplen or 2.0) * sr), sr)
        max_loop = min(int((maxlooplen or best['duration']) * sr), candidate_samples)

    if min_loop >= max_loop:
        max_loop = candidate_samples

    # ── Find loop start (snap to zero crossing) ───────────────────────────
    raw_start = int(best['start_time'] * sr)
    start_sample = snap_to_zero_crossing(y, raw_start)

    # ── Find best loop end via cross-correlation ──────────────────────────
    print("\nSearching for best loop end point via cross-correlation...")
    end_sample = find_best_loop_end(
        y, sr,
        start_sample=start_sample,
        min_loop_samples=min_loop,
        max_loop_samples=max_loop,
    )
    end_sample = snap_to_zero_crossing(y, end_sample)

    # ── Sanity check ──────────────────────────────────────────────────────
    if end_sample <= start_sample:
        end_sample = start_sample + min_loop

    loop_raw = y[start_sample:end_sample]
    if len(loop_raw) == 0:
        raise RuntimeError("Loop extraction resulted in empty audio. Check your parameters.")

    # ── Crossfade for seamless looping ────────────────────────────────────
    print(f"  Applying {crossfade_ms}ms crossfade for seamless loop...")
    loop = apply_loop_crossfade(loop_raw, sr, crossfade_ms=crossfade_ms)

    # ── Report & export ───────────────────────────────────────────────────
    abs_loop_start = offset_sec + start_sample / sr
    abs_loop_end   = offset_sec + end_sample   / sr

    print(f"\n{'─'*50}")
    print(f"  Loop start : {abs_loop_start:.3f}s (absolute)")
    print(f"  Loop end   : {abs_loop_end:.3f}s (absolute)")
    print(f"  Loop length: {len(loop)/sr:.3f}s")
    print(f"  Sample rate: {sr}Hz")
    print(f"{'─'*50}")

    sf.write(output_path, loop, sr)
    print(f"\nSaved: {output_path}")
    print("Done! Load the output in any audio player with looping enabled.")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Drone Sound Detector & Loop Extractor',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Parameters guide:
  --stability      0.0–1.0. Higher = stricter (only very stable regions qualify).
                   Use 0.3–0.5 for most drones. Lower to 0.1 for noisy/evolving drones.
  --crossfade      Crossfade in ms at the loop seam. 100–300ms is usually ideal.
                   Higher values give smoother loops at the cost of a shorter clip.
  --target-duration  Hint for how long you want the loop. The algorithm finds the
                   best matching end point within ±50% of this duration.
  --candidates     How many drone regions to show/consider. Default 3.

Examples:
  python drone_looper.py pad.mp3 loop.wav
  python drone_looper.py texture.wav loop.wav --ini 10 --fin 60
  python drone_looper.py ambient.mp3 loop.wav --target-duration 8 --crossfade 300
  python drone_looper.py synth.wav loop.wav --stability 0.35 --candidates 5
  python drone_looper.py tone.mp3 loop.wav --ini 5 --fin 40 --minlooplen 4 --maxlooplen 12
        """
    )

    parser.add_argument('input',  help='Input audio file (mp3, wav, flac, ogg…)')
    parser.add_argument('output', help='Output loop file')

    parser.add_argument('-i', '--ini',  type=float, default=None,
                        help='Search interval start in seconds (default: 0)')
    parser.add_argument('-f', '--fin',  type=float, default=None,
                        help='Search interval end in seconds (default: end of file)')

    parser.add_argument('--minlooplen', type=float, default=None,
                        help='Minimum loop length in seconds')
    parser.add_argument('--maxlooplen', type=float, default=None,
                        help='Maximum loop length in seconds')
    parser.add_argument('--target-duration', type=float, default=None,
                        help='Desired loop length in seconds (best-effort)')

    parser.add_argument('--stability', type=float, default=0.50,
                        help='Drone stability threshold 0.0–1.0 (default: 0.50)')
    parser.add_argument('--crossfade', type=int, default=200,
                        help='Crossfade length in milliseconds for seamless loop (default: 200)')
    parser.add_argument('--candidates', type=int, default=3,
                        help='Number of drone candidates to evaluate (default: 3)')

    args = parser.parse_args()

    if not (0.0 <= args.stability <= 1.0):
        print("Error: --stability must be between 0.0 and 1.0", file=sys.stderr)
        sys.exit(1)
    if args.crossfade < 0:
        print("Error: --crossfade must be >= 0", file=sys.stderr)
        sys.exit(1)

    try:
        create_drone_loop(
            audio_path=args.input,
            output_path=args.output,
            ini=args.ini,
            fin=args.fin,
            minlooplen=args.minlooplen,
            maxlooplen=args.maxlooplen,
            target_duration=args.target_duration,
            stability=args.stability,
            crossfade_ms=args.crossfade,
            candidates=args.candidates,
        )
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
