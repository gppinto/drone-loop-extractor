#!/usr/bin/env python3
"""
Drone Sound Detector & Loop Extractor
======================================
Finds continuous, stable drone segments in audio and extracts seamlessly
loopable clips. No BPM detection.

Fixes in this version:
  - Short loops supported (down to ~100ms default)
  - Ultrabass uses FFT bin masking instead of unstable Butterworth filter
  - Transients (hammering, clicks, hits) act as HARD GATES: any frame with
    a strong transient scores 0, splitting the drone region cleanly

Examples:
  python drone_looper.py pad.mp3 loop.wav
  python drone_looper.py engine.mp3 loops/ --all-loops
  python drone_looper.py hum.mp3 loop.mp3 --tone bass --format mp3
  python drone_looper.py ambient.mp3 loops/ --all-loops --tone mid --format mp3
  python drone_looper.py texture.wav loop.wav --ini 10 --fin 60 --target-duration 8
  python drone_looper.py big.mp3 out/ --all-loops --stability 0.3 --candidates 15
  python drone_looper.py tone.mp3 loop.wav --minlooplen 0.1 --maxlooplen 1.0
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


# ─────────────────────────────────────────────
# TONE BAND DEFINITIONS  (Hz)
# ─────────────────────────────────────────────

TONE_BANDS = {
    'ultrabass': (20,    80),
    'bass':      (80,   300),
    'mid':       (300,  3000),
    'high':      (3000, 16000),
}


# ─────────────────────────────────────────────
# STEP 1: Load audio
# ─────────────────────────────────────────────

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


# ─────────────────────────────────────────────
# STEP 2: FFT-bin-masked STFT for tone bands
#
# Instead of a time-domain Butterworth (numerically unstable for
# ultrabass at high sample rates), we compute the full STFT and then
# zero out bins outside the desired band before scoring.
# ─────────────────────────────────────────────

def get_masked_stft(y, sr, low_hz, high_hz, n_fft=2048, hop_length=512):
    """Return STFT magnitude with only the target frequency band active."""
    stft = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    mask = (freqs >= low_hz) & (freqs <= high_hz)
    if mask.sum() == 0:
        raise ValueError(f"No FFT bins in {low_hz}-{high_hz}Hz at sr={sr} n_fft={n_fft}")

    stft_masked = stft.copy()
    stft_masked[~mask, :] = 0.0
    return stft_masked, freqs, mask


# ─────────────────────────────────────────────
# STEP 3: Drone scoring
#
# Key change: transients are a HARD GATE.
# If onset strength in a frame exceeds `onset_gate`, score = 0
# regardless of RMS or spectral stability. This cleanly splits
# drone regions at hammer hits, clicks, and beats.
# ─────────────────────────────────────────────

def compute_drone_score(y, sr, tone=None,
                        frame_length=2048, hop_length=512,
                        onset_gate=0.40):
    """
    Score each frame 0.0-1.0 for drone-likeness.

    onset_gate: normalised onset strength above which a frame is
                forced to 0 (hard transient rejection). 0.0=reject all
                transients, 1.0=never reject (soft only).
    """

    # ── STFT (full or band-masked) ────────────────────────────────────────
    if tone:
        low_hz, high_hz = TONE_BANDS[tone]
        stft, freqs, band_mask = get_masked_stft(
            y, sr, low_hz, high_hz,
            n_fft=frame_length, hop_length=hop_length
        )
        n_active = band_mask.sum()
        print(f"  Band {tone.upper()} ({low_hz}-{high_hz}Hz): "
              f"{n_active} active FFT bins out of {len(freqs)}")
    else:
        stft = np.abs(librosa.stft(y, n_fft=frame_length, hop_length=hop_length))

    # ── RMS stability ─────────────────────────────────────────────────────
    # Compute RMS from the (possibly masked) STFT power
    power = stft ** 2
    rms   = np.sqrt(power.mean(axis=0) + 1e-12)

    rms_smooth = np.convolve(rms, np.ones(5) / 5, mode='same')
    rms_var    = np.abs(rms - rms_smooth) / (rms_smooth + 1e-8)
    rms_stability = 1.0 - np.clip(rms_var * 5, 0, 1)

    # ── Spectral flux ─────────────────────────────────────────────────────
    stft_norm  = stft / (stft.sum(axis=0, keepdims=True) + 1e-8)
    flux       = np.concatenate([[0], np.sum(np.diff(stft_norm, axis=1) ** 2, axis=0)])
    flux_norm  = flux / (flux.max() + 1e-8)
    flux_stability = 1.0 - np.clip(flux_norm * 3, 0, 1)

    # ── Onset strength ────────────────────────────────────────────────────
    # Always computed on the FULL spectrum so we don't miss transients
    # even when a tone band is selected
    onset_env  = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    onset_norm = onset_env / (onset_env.max() + 1e-8)

    # Soft penalty component (still contributes to score smoothly)
    onset_soft = 1.0 - np.clip(onset_norm * 2, 0, 1)

    # ── Align lengths ─────────────────────────────────────────────────────
    n = min(len(rms_stability), len(flux_stability),
            len(onset_soft), len(onset_norm))
    rms_stability  = rms_stability[:n]
    flux_stability = flux_stability[:n]
    onset_soft     = onset_soft[:n]
    onset_norm     = onset_norm[:n]

    # ── Combined score ────────────────────────────────────────────────────
    scores = (
        0.45 * rms_stability +
        0.45 * flux_stability +
        0.10 * onset_soft
    )

    # ── HARD GATE: any frame with strong onset → score = 0 ────────────────
    # This is the key fix: hammering/clicking splits the drone region cleanly
    transient_mask = onset_norm > onset_gate
    scores[transient_mask] = 0.0

    if transient_mask.sum() > 0:
        print(f"  Hard-gated {transient_mask.sum()} transient frames "
              f"(onset > {onset_gate:.2f})")

    times = librosa.frames_to_time(np.arange(n), sr=sr, hop_length=hop_length)
    return scores, times


# ─────────────────────────────────────────────
# STEP 4: Find drone candidates
# ─────────────────────────────────────────────

def find_drone_candidates(scores, times, sr,
                          stability_threshold=0.50,
                          min_duration=0.5,
                          max_candidates=20):
    """
    Find contiguous regions where score >= threshold for long enough.
    Because transients are hard-gated to 0, hammer hits naturally split
    regions — no special handling needed here.
    """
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
    return candidates[:max_candidates]


# ─────────────────────────────────────────────
# STEP 5: Cross-correlation loop end search
# ─────────────────────────────────────────────

def find_best_loop_end(y, sr, start_sample, min_loop_samples, max_loop_samples,
                       match_window_ms=80):
    """
    Find the end point whose audio best matches the audio at start_sample.
    Works at any length — short loops (100ms) to long loops (minutes).
    """
    match_window = int(sr * match_window_ms / 1000)
    # For very short loops, shrink match window to fit
    match_window = min(match_window, min_loop_samples // 2)
    match_window = max(match_window, 32)

    reference = y[start_sample:start_sample + match_window]
    if len(reference) < 16:
        return start_sample + min_loop_samples

    best_score = -np.inf
    best_end   = start_sample + min_loop_samples

    search_start = start_sample + min_loop_samples
    search_end   = min(start_sample + max_loop_samples, len(y) - match_window)

    if search_start >= search_end:
        return best_end

    # Step size: ~5ms for short loops, ~10ms for long
    loop_dur_s = (max_loop_samples - min_loop_samples) / sr
    step = max(1, int(sr * (0.005 if loop_dur_s < 2.0 else 0.010)))

    for candidate_end in range(search_start, search_end, step):
        w0 = candidate_end - match_window // 2
        w1 = w0 + match_window
        if w1 > len(y):
            break
        cw = y[w0:w1]
        if len(cw) < len(reference):
            continue

        seg   = cw[:len(reference)]
        denom = np.linalg.norm(reference) * np.linalg.norm(seg) + 1e-8
        corr  = correlate(seg, reference, mode='valid')
        score = float(np.max(corr)) / denom

        if score > best_score:
            best_score = score
            best_end   = candidate_end

    print(f"    Cross-correlation score: {best_score:.4f}")
    return best_end


# ─────────────────────────────────────────────
# STEP 6: Crossfade
# ─────────────────────────────────────────────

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


# ─────────────────────────────────────────────
# STEP 7: Zero-crossing snap
# ─────────────────────────────────────────────

def snap_to_zero_crossing(y, sample, search_samples=512):
    lo = max(0, sample - search_samples)
    hi = min(len(y), sample + search_samples)
    zc = np.where(np.diff(np.sign(y[lo:hi])))[0]
    if len(zc) == 0:
        return sample
    closest = zc[np.argmin(np.abs(zc - (sample - lo)))]
    return lo + int(closest)


# ─────────────────────────────────────────────
# STEP 8: Save (wav or mp3)
# ─────────────────────────────────────────────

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


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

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
    scores, times = compute_drone_score(
        y, sr, tone=tone, onset_gate=onset_gate
    )
    print(f"  Mean score: {np.mean(scores):.3f} | Max: {np.max(scores):.3f}")

    # Default min loop = 100ms
    min_dur    = minlooplen if minlooplen else 0.1
    min_detect = max(min_dur, 0.1)   # at least 100ms to be a candidate

    drone_candidates = find_drone_candidates(
        scores, times, sr,
        stability_threshold=stability,
        min_duration=min_detect,
        max_candidates=candidates,
    )

    if not drone_candidates:
        print(f"\nNo candidates at stability={stability:.2f}. Relaxing to 0.25...")
        drone_candidates = find_drone_candidates(
            scores, times, sr,
            stability_threshold=0.25,
            min_duration=min_detect,
            max_candidates=candidates,
        )
        if not drone_candidates:
            raise RuntimeError(
                "No drone regions found. Try a wider [ini,fin], lower "
                "--stability, or higher --onset-gate."
            )

    print(f"\nFound {len(drone_candidates)} drone candidate(s):")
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
              f"{offset_sec+cand['end_time']:.2f}s ...")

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

        # Only crossfade if loop is long enough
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


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Drone Sound Detector & Loop Extractor',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Tone bands (--tone):
  ultrabass   20-80 Hz      sub-bass rumble (uses FFT bin masking, stable)
  bass        80-300 Hz     body, warmth, engine fundamental
  mid         300-3000 Hz   presence, machinery tone, voice
  high        3000-16000 Hz air, hiss, shimmer

  Analysis is done on the selected band. Exported audio is always
  full-spectrum from the original file.

Transient rejection (--onset-gate):
  Any frame where onset strength exceeds this value is hard-gated to
  score=0, splitting the drone region at that point. Lower values
  reject more aggressively. Default 0.40.
  Example: hammering in the middle of a drone will create a gap,
  giving you two clean drone regions around the impact.

Loop length:
  Default minimum is 100ms. Set --minlooplen 0.05 for 50ms, etc.
  --target-duration hints at the desired output length.

Examples:
  python drone_looper.py pad.mp3 loop.wav
  python drone_looper.py engine.mp3 loops/ --all-loops
  python drone_looper.py hum.mp3 loop.mp3 --tone bass --format mp3
  python drone_looper.py ambient.mp3 loops/ --all-loops --tone mid --format mp3
  python drone_looper.py texture.wav loop.wav --ini 10 --fin 60 --target-duration 8
  python drone_looper.py big.mp3 out/ --all-loops --stability 0.3 --candidates 15
  python drone_looper.py noisy.mp3 out.wav --onset-gate 0.25  # stricter transient gate
        """
    )

    parser.add_argument('input',  help='Input audio file (mp3, wav, flac, ogg...)')
    parser.add_argument('output', help='Output file (single) or folder (--all-loops)')

    parser.add_argument('-i', '--ini',  type=float, default=None,
                        help='Search interval start in seconds')
    parser.add_argument('-f', '--fin',  type=float, default=None,
                        help='Search interval end in seconds')
    parser.add_argument('--minlooplen',      type=float, default=None,
                        help='Minimum loop length in seconds (default: 0.1)')
    parser.add_argument('--maxlooplen',      type=float, default=None,
                        help='Maximum loop length in seconds')
    parser.add_argument('--target-duration', type=float, default=None,
                        help='Desired loop length in seconds (best-effort)')
    parser.add_argument('--stability',  type=float, default=0.50,
                        help='Drone stability threshold 0.0-1.0 (default: 0.50)')
    parser.add_argument('--onset-gate', type=float, default=0.40,
                        help='Normalised onset strength above which a frame is '
                             'hard-rejected as a transient (default: 0.40). '
                             'Lower = stricter.')
    parser.add_argument('--crossfade',  type=int,   default=200,
                        help='Crossfade length in milliseconds (default: 200)')
    parser.add_argument('--candidates', type=int,   default=10,
                        help='Max drone candidates to detect (default: 10)')
    parser.add_argument('--tone', choices=list(TONE_BANDS.keys()), default=None,
                        help='Focus analysis on: ultrabass, bass, mid, high')
    parser.add_argument('--all-loops', action='store_true',
                        help='Extract every drone region found (output = folder)')
    parser.add_argument('--format', choices=['wav', 'mp3'], default='wav',
                        dest='fmt',
                        help='Output format: wav (default) or mp3 (needs ffmpeg)')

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
