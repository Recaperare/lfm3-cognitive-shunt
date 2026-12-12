"""
vocal_dsp.py — Pure-NumPy Clinical Vocal Biometrics Extractor (CSVA Step 5)

Extracts 8 core, clinically grounded acoustic biomarkers from raw (pre-normalized)
conversational speech PCM without external DSP dependencies (NumPy + stdlib only,
CPU-only, zero VRAM).

Core 8 Metrics:
  Prosody / Tempo : pause_ratio, articulation_rate_sps
  Pitch / Arousal : f0_median_hz, f0_iqr_st (semitones)
  Energy / Breath : rms_dbfs (pre-normalized), dynamic_range_db
  Laryngeal Qual. : cpps_db (smoothed cepstral peak prominence), spectral_tilt_db (alpha ratio)

Quality Gates:
  duration_s, speech_span_s, voiced_s, voiced_ratio, snr_est_db, baseline_eligible
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np


# Analysis framing constants (standard clinical speech windows)
_FRAME_MS = 40.0         # 40 ms -> >= 2.4 cycles even at 60 Hz deep voice
_HOP_MS = 10.0           # 10 ms -> 100 Hz frame rate
_F0_MIN_HZ = 60.0
_F0_MAX_HZ = 400.0
_VOICING_THRESH = 0.45   # Standard Praat/Boersma voicing threshold
_PAUSE_MIN_MS = 120.0    # Exclude short plosive consonant closures (< 120 ms)
_CPPS_MAX_HZ = 5000.0    # Praat/ASHA clinical power-cepstrogram upper frequency limit
_EPS = 1e-12


def _to_mono_float64(pcm: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """Convert raw PCM16 bytes or numpy array to 1D float64 in [-1.0, 1.0] without gain scaling."""
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        raw = np.frombuffer(pcm, dtype="<i2")
        x = raw.astype(np.float64) / 32768.0
    elif isinstance(pcm, np.ndarray):
        arr = pcm
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if np.issubdtype(arr.dtype, np.integer):
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), abs(info.max)))
            x = arr.astype(np.float64) / scale
        else:
            x = arr.astype(np.float64, copy=True)
    else:
        raise TypeError(f"Unsupported PCM type: {type(pcm).__name__}")

    if x.size == 0:
        return x

    # Replace any non-finite samples defensively and remove DC offset only (preserve true RMS)
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = x - float(np.mean(x))
    return x


def _boxcar_smooth_1d(arr: np.ndarray, width: int, axis: int) -> np.ndarray:
    """Centered edge-padded moving average along `axis` in pure NumPy."""
    if width <= 1 or arr.shape[axis] <= 1:
        return arr
    width = min(width, arr.shape[axis])
    if width % 2 == 0:
        width = max(1, width - 1)
    if width <= 1:
        return arr

    pad = width // 2
    pad_spec = [(0, 0)] * arr.ndim
    pad_spec[axis] = (pad, pad)
    padded = np.pad(arr, pad_spec, mode="edge")

    zero_shape = list(padded.shape)
    zero_shape[axis] = 1
    zeros = np.zeros(zero_shape, dtype=padded.dtype)
    cs = np.cumsum(np.concatenate([zeros, padded], axis=axis), axis=axis)

    sl_hi = [slice(None)] * arr.ndim
    sl_lo = [slice(None)] * arr.ndim
    sl_hi[axis] = slice(width, None)
    sl_lo[axis] = slice(None, -width)
    return (cs[tuple(sl_hi)] - cs[tuple(sl_lo)]) / float(width)


def _compute_pitch_and_voicing(
    mag_sq: np.ndarray,
    frame_db: np.ndarray,
    win: np.ndarray,
    frame_len: int,
    sr: int,
    n_fft: int,
    speech_p90_db: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Boersma (1993) Hann-windowed normalized autocorrelation + McLeod first-peak rule.
    Reuses the precomputed STFT power spectrum `mag_sq`.
    Returns (voiced_mask, f0_hz_per_frame, r_peak_per_frame).
    """
    n_frames = mag_sq.shape[0]
    voiced_mask = np.zeros(n_frames, dtype=bool)
    f0_vals = np.full(n_frames, np.nan, dtype=np.float64)
    r_peaks = np.zeros(n_frames, dtype=np.float64)

    lag_min = max(2, int(sr / _F0_MAX_HZ))
    lag_max = min(int(sr / _F0_MIN_HZ), int(0.65 * frame_len))
    if lag_max <= lag_min + 2:
        return voiced_mask, f0_vals, r_peaks

    # Energy gate to skip pure silence frames
    energy_gate_db = max(-52.0, speech_p90_db - 24.0)
    cand_indices = np.flatnonzero(frame_db > energy_gate_db)
    if cand_indices.size == 0:
        return voiced_mask, f0_vals, r_peaks

    # Window autocorrelation (computed once)
    win_spec = np.fft.rfft(win, n=n_fft)
    win_ac = np.fft.irfft(win_spec.real ** 2 + win_spec.imag ** 2, n=n_fft)
    win_ac_norm = np.maximum(win_ac[lag_min : lag_max + 1] / (win_ac[0] + _EPS), 1e-6)

    # Autocorrelation directly from shared STFT power spectrum
    ac = np.fft.irfft(mag_sq[cand_indices], n=n_fft, axis=1)
    ac0 = np.maximum(ac[:, 0:1], _EPS)
    r_slice = np.clip((ac[:, lag_min : lag_max + 1] / ac0) / win_ac_norm[None, :], -1.0, 1.0)

    for idx_pos, frame_idx in enumerate(cand_indices):
        r = r_slice[idx_pos]
        # Interior local maxima
        peaks = np.flatnonzero((r[1:-1] > r[:-2]) & (r[1:-1] >= r[2:])) + 1
        if peaks.size == 0:
            continue

        peak_vals = r[peaks]
        max_val = float(np.max(peak_vals))
        r_peaks[frame_idx] = max_val

        if max_val < _VOICING_THRESH:
            continue

        # McLeod first-peak rule: choose earliest peak >= 0.88 * max to prevent octave halving
        chosen_pos = int(peaks[np.argmax(peak_vals >= 0.88 * max_val)])
        chosen_val = float(r[chosen_pos])

        # Parabolic sub-sample lag refinement
        y_m, y_0, y_p = float(r[chosen_pos - 1]), chosen_val, float(r[chosen_pos + 1])
        denom = y_m - 2.0 * y_0 + y_p
        delta = 0.5 * (y_m - y_p) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))

        refined_lag = float(lag_min + chosen_pos) + delta
        f0 = float(sr) / refined_lag
        if _F0_MIN_HZ <= f0 <= _F0_MAX_HZ:
            voiced_mask[frame_idx] = True
            f0_vals[frame_idx] = f0
            r_peaks[frame_idx] = chosen_val

    return voiced_mask, f0_vals, r_peaks


def _compute_cpps_db(
    mag_sq: np.ndarray,
    voiced_mask: np.ndarray,
    sr: int,
    n_fft: int,
) -> float | None:
    """
    Smoothed Cepstral Peak Prominence (CPPS, dB) over voiced frames.
    Matches Praat/ASHA clinical standard: 0–5000 Hz vocal band power cepstrum,
    ~30 ms time smoothing, ~0.5 ms quefrency smoothing, OLS trend baseline (gain-invariant).
    """
    if int(np.sum(voiced_mask)) < 5:
        return None

    # Band-limit power spectrum to 0..5000 Hz (clinical vocal harmonic range)
    df = float(sr) / float(n_fft)
    f_cap = min(_CPPS_MAX_HZ, 0.48 * float(sr))
    k_max = int(round(f_cap / df))
    k_max = min(mag_sq.shape[1] - 1, max(32, (k_max // 16) * 16))
    n_cep = 2 * k_max
    sr_cep = 2.0 * float(k_max) * df  # Effective quefrency sample rate (Hz)

    # Quefrency search range corresponding to 60–330 Hz vocal fundamental
    q_min = max(2, int(sr_cep / 330.0))
    q_max = min(n_cep // 2 - 2, int(sr_cep / _F0_MIN_HZ))
    if q_max <= q_min + 5:
        return None

    # Clinical ~0.5 ms quefrency smoothing (Maryn & Weenink / Praat default)
    quef_smooth_w = max(3, int(round(0.0005 * sr_cep)) | 1)
    q_slice_start = max(1, min(q_min - quef_smooth_w, int(sr_cep / 600.0)))
    q_slice_end = min(n_cep // 2, q_max + quef_smooth_w + 1)

    # Power cepstrum in dB across all frames first so time-smoothing stays contiguous
    log_pow = np.log(mag_sq[:, : k_max + 1] + _EPS)
    cep = np.fft.irfft(log_pow, n=n_cep, axis=1)[:, q_slice_start:q_slice_end]
    cep_db = 10.0 * np.log10(cep ** 2 + _EPS)

    # 2D smoothing: ~30 ms in time (3 frames @ 10 ms hop) and ~0.5 ms in quefrency
    cep_smooth = _boxcar_smooth_1d(cep_db, width=3, axis=0)
    cep_smooth = _boxcar_smooth_1d(cep_smooth, width=quef_smooth_w, axis=1)

    rel_min = q_min - q_slice_start
    rel_max = q_max - q_slice_start
    seg = cep_smooth[voiced_mask, rel_min : rel_max + 1]
    if seg.shape[0] < 5 or seg.shape[1] < 6:
        return None

    # Vectorized OLS regression line per voiced frame
    x_q = np.arange(seg.shape[1], dtype=np.float64)
    x_c = x_q - float(np.mean(x_q))
    denom = float(np.sum(x_c ** 2))
    if denom <= _EPS:
        return None

    y_mean = np.mean(seg, axis=1, keepdims=True)
    slope = np.sum((seg - y_mean) * x_c[None, :], axis=1, keepdims=True) / denom
    trend = y_mean + slope * x_c[None, :]

    peak_idx = np.argmax(seg, axis=1)
    rows = np.arange(seg.shape[0])
    cpp_vals = seg[rows, peak_idx] - trend[rows, peak_idx]
    return float(np.median(cpp_vals))


def _compute_articulation_rate(
    mag_sq: np.ndarray,
    freqs: np.ndarray,
    active_mask: np.ndarray,
    hop_s: float,
) -> float | None:
    """
    Estimate syllable nuclei per second of active (non-pause) speech using
    the smoothed 300–3000 Hz vowel-band energy envelope.
    """
    active_count = int(np.sum(active_mask))
    active_s = active_count * hop_s
    if active_s < 0.25:
        return None

    band_mask = (freqs >= 300.0) & (freqs <= 3000.0)
    if not np.any(band_mask):
        return None

    band_db = 10.0 * np.log10(np.mean(mag_sq[:, band_mask], axis=1) + _EPS)

    # 5-frame (~50 ms) smooth Hann kernel to suppress micro-ripples
    kernel = np.array([0.10, 0.25, 0.30, 0.25, 0.10], dtype=np.float64)
    if band_db.size >= 5:
        padded = np.pad(band_db, (2, 2), mode="edge")
        env = np.convolve(padded, kernel, mode="valid")
    else:
        env = band_db

    band_p90 = float(np.percentile(env[active_mask], 90))
    peak_floor_db = band_p90 - 18.0

    raw_peaks = np.flatnonzero((env[1:-1] > env[:-2]) & (env[1:-1] >= env[2:])) + 1
    cand_peaks = [int(p) for p in raw_peaks if active_mask[p] and env[p] >= peak_floor_db]
    if not cand_peaks:
        return None

    # Enforce >= 100 ms spacing and >= 2.0 dB inter-peak dip prominence
    min_gap_frames = max(1, int(round(0.100 / hop_s)))
    accepted: list[int] = [cand_peaks[0]]
    for p in cand_peaks[1:]:
        prev = accepted[-1]
        valley = float(np.min(env[prev : p + 1]))
        prominence = min(float(env[prev]), float(env[p])) - valley
        if (p - prev) < min_gap_frames or prominence < 2.0:
            if env[p] > env[prev]:
                accepted[-1] = p
        else:
            accepted.append(p)

    return float(len(accepted)) / active_s


def _compute_pause_ratio(active_mask: np.ndarray, hop_s: float) -> tuple[float | None, float]:
    """
    Compute intra-utterance pause ratio (>= 120 ms silent runs) strictly inside
    the trimmed [first_active : last_active] speech span so VAD padding is excluded.
    Returns (pause_ratio, speech_span_s).
    """
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0:
        return None, 0.0

    start = int(active_idx[0])
    end = int(active_idx[-1]) + 1
    span = active_mask[start:end]
    span_s = float(span.size) * hop_s
    if span_s < 0.25:
        return None, span_s

    min_pause_frames = max(1, int(round((_PAUSE_MIN_MS / 1000.0) / hop_s)))
    inactive = ~span
    pause_frames = 0
    run = 0
    for is_silent in inactive:
        if is_silent:
            run += 1
        else:
            if run >= min_pause_frames:
                pause_frames += run
            run = 0
    if run >= min_pause_frames:
        pause_frames += run

    return float(pause_frames) / float(span.size), span_s


def extract_vocal_biometrics(
    pcm: bytes | bytearray | memoryview | np.ndarray,
    sample_rate: int = 24000,
    *,
    min_voiced_s: float = 1.5,
    min_snr_db: float = 10.0,
) -> dict[str, Any]:
    """
    Extract the 8 core clinical vocal biomarkers + quality gates from raw PCM audio.

    Important: Pass *pre-normalized* audio so `rms_dbfs` preserves true vocal loudness.
    """
    t0 = time.perf_counter()

    x = _to_mono_float64(pcm)
    sr = int(sample_rate)
    duration_s = float(x.size) / float(sr) if sr > 0 else 0.0

    def _empty_result() -> dict[str, Any]:
        return {
            "pause_ratio": None,
            "articulation_rate_sps": None,
            "f0_median_hz": None,
            "f0_iqr_st": None,
            "rms_dbfs": None,
            "dynamic_range_db": None,
            "cpps_db": None,
            "spectral_tilt_db": None,
            "duration_s": round(duration_s, 3),
            "speech_span_s": 0.0,
            "voiced_s": 0.0,
            "voiced_ratio": 0.0,
            "snr_est_db": None,
            "baseline_eligible": False,
            "dsp_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    frame_len = max(64, int(round((_FRAME_MS / 1000.0) * sr)))
    hop_len = max(16, int(round((_HOP_MS / 1000.0) * sr)))
    hop_s = float(hop_len) / float(sr)

    if sr < 8000 or x.size < frame_len:
        return _empty_result()

    # Zero-copy strided framing
    all_windows = np.lib.stride_tricks.sliding_window_view(x, frame_len)
    frames = all_windows[::hop_len]
    n_frames = frames.shape[0]
    if n_frames < 3:
        return _empty_result()

    # Frame energy (pre-normalized dBFS)
    frame_power = np.mean(frames ** 2, axis=1)
    frame_db = 10.0 * np.log10(frame_power + _EPS)

    noise_db = float(np.percentile(frame_db, 10))
    speech_p90_db = float(np.percentile(frame_db, 90))
    if speech_p90_db <= -65.0:
        return _empty_result()

    n_fft = 1 << int(np.ceil(np.log2(max(2 * frame_len, 512))))
    win = np.hanning(frame_len)

    # Single shared STFT power spectrum (reused by Pitch, CPPS, Spectral Tilt, Articulation Rate)
    w_frames = (frames - np.mean(frames, axis=1, keepdims=True)) * win[None, :]
    spec = np.fft.rfft(w_frames, n=n_fft, axis=1)
    mag_sq = spec.real ** 2 + spec.imag ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    # 1. Pitch & voicing via Boersma normalized autocorrelation
    voiced_mask, f0_vals, r_peaks = _compute_pitch_and_voicing(
        mag_sq, frame_db, win, frame_len, sr, n_fft, speech_p90_db
    )

    # 2. Active speech mask (voiced frames + unvoiced speech consonants above noise floor)
    energy_active_thresh = max(-52.0, speech_p90_db - 22.0)
    active_mask = voiced_mask | ((frame_db > energy_active_thresh) & (frame_db > noise_db + 6.0))

    # 3. SNR estimate (uses pause noise floor when pauses exist; falls back to voiced HNR for continuous clips)
    energy_snr_db = speech_p90_db - noise_db
    has_pauses = float(np.mean(frame_db < (speech_p90_db - 15.0))) >= 0.05
    if has_pauses:
        snr_est_db = float(np.clip(energy_snr_db, -10.0, 70.0))
    elif np.any(voiced_mask):
        r_v = np.clip(r_peaks[voiced_mask], 0.01, 0.9999)
        hnr_db = float(np.median(10.0 * np.log10(r_v / (1.0 - r_v))))
        snr_est_db = float(np.clip(max(energy_snr_db, hnr_db), -10.0, 70.0))
    else:
        snr_est_db = float(np.clip(energy_snr_db, -10.0, 70.0))

    # --- Metric 1 & 2: Prosody & Tempo ---
    pause_ratio, speech_span_s = _compute_pause_ratio(active_mask, hop_s)
    articulation_rate_sps = _compute_articulation_rate(mag_sq, freqs, active_mask, hop_s)

    # --- Metric 3 & 4: Pitch & Autonomic Tone ---
    f0_voiced = f0_vals[voiced_mask]
    f0_median_hz: float | None = None
    f0_iqr_st: float | None = None
    if f0_voiced.size >= 5:
        raw_med = float(np.median(f0_voiced))
        # Trim isolated octave-glitch outliers outside ~1 octave around speaker median
        clean_f0 = f0_voiced[(f0_voiced >= 0.48 * raw_med) & (f0_voiced <= 2.10 * raw_med)]
        if clean_f0.size >= 5:
            f0_median_hz = float(np.median(clean_f0))
            if clean_f0.size >= 15:
                q25, q75 = np.percentile(clean_f0, [25, 75])
                if q25 > 0.0 and q75 >= q25:
                    f0_iqr_st = float(12.0 * np.log2(q75 / q25))

    # --- Metric 5 & 6: Respiratory Drive & Energy (pre-normalized active speech) ---
    rms_dbfs: float | None = None
    dynamic_range_db: float | None = None
    active_count = int(np.sum(active_mask))
    if active_count >= 5:
        rms_dbfs = float(10.0 * np.log10(float(np.mean(frame_power[active_mask])) + _EPS))
        if active_count >= 15:
            p10, p90 = np.percentile(frame_db[active_mask], [10, 90])
            dynamic_range_db = float(max(0.0, p90 - p10))

    # --- Metric 7: CPPS (dB) ---
    cpps_db = _compute_cpps_db(mag_sq, voiced_mask, sr, n_fft)

    # --- Metric 8: Spectral Tilt / Alpha Ratio (1–4 kHz vs 50–1000 Hz, voiced frames) ---
    spectral_tilt_db: float | None = None
    if int(np.sum(voiced_mask)) >= 5:
        low_mask = (freqs >= 50.0) & (freqs < 1000.0)
        high_mask = (freqs >= 1000.0) & (freqs <= 4000.0)
        if np.any(low_mask) and np.any(high_mask):
            e_low = np.sum(mag_sq[voiced_mask][:, low_mask], axis=1)
            e_high = np.sum(mag_sq[voiced_mask][:, high_mask], axis=1)
            tilt_frames = 10.0 * np.log10((e_high + _EPS) / (e_low + _EPS))
            spectral_tilt_db = float(np.median(tilt_frames))

    # Quality gates
    voiced_s = float(np.sum(voiced_mask)) * hop_s
    denom_s = speech_span_s if speech_span_s > 0.0 else duration_s
    voiced_ratio = float(np.clip(voiced_s / denom_s, 0.0, 1.0)) if denom_s > 0.0 else 0.0

    baseline_eligible = bool(
        voiced_s >= float(min_voiced_s)
        and snr_est_db >= float(min_snr_db)
        and f0_median_hz is not None
        and cpps_db is not None
        and rms_dbfs is not None
    )

    def _r(val: float | None, digits: int = 2) -> float | None:
        return None if val is None else round(float(val), digits)

    return {
        "pause_ratio": _r(pause_ratio, 3),
        "articulation_rate_sps": _r(articulation_rate_sps, 2),
        "f0_median_hz": _r(f0_median_hz, 2),
        "f0_iqr_st": _r(f0_iqr_st, 2),
        "rms_dbfs": _r(rms_dbfs, 2),
        "dynamic_range_db": _r(dynamic_range_db, 2),
        "cpps_db": _r(cpps_db, 2),
        "spectral_tilt_db": _r(spectral_tilt_db, 2),
        "duration_s": round(duration_s, 3),
        "speech_span_s": round(speech_span_s, 3),
        "voiced_s": round(voiced_s, 3),
        "voiced_ratio": round(voiced_ratio, 3),
        "snr_est_db": _r(snr_est_db, 2),
        "baseline_eligible": baseline_eligible,
        "dsp_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _synth_voice(
    duration_s: float = 4.5,
    sr: int = 24000,
    f0_base: float = 130.0,
    pitch_mod_hz: float = 12.0,
    syllable_hz: float = 4.0,
    harmonic_rolloff: float = 1.15,
    noise_level: float = 0.004,
    pauses: tuple[tuple[float, float], ...] = ((1.4, 1.85), (3.1, 3.55)),
    seed: int = 42,
) -> bytes:
    """Generate a realistic harmonic speech-like test clip as PCM16 LE bytes."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration_s * sr), dtype=np.float64) / float(sr)

    # Instantaneous pitch with slow prosodic contour
    f0_t = f0_base + pitch_mod_hz * np.sin(2.0 * np.pi * 0.45 * t)
    phase = 2.0 * np.pi * np.cumsum(f0_t) / float(sr)

    # Harmonic stack spanning vocal range (up to ~4.8 kHz)
    sig = np.zeros_like(t)
    for h in range(1, 36):
        amp = 1.0 / (float(h) ** harmonic_rolloff)
        sig += amp * np.sin(float(h) * phase)
    sig /= np.max(np.abs(sig)) + _EPS

    # Syllable-rate amplitude modulation
    env = 0.25 + 0.75 * (0.5 * (1.0 + np.sin(2.0 * np.pi * syllable_hz * t))) ** 1.5
    # Add VAD-like leading/trailing silence + internal pauses
    gate = np.ones_like(t)
    gate[(t < 0.25) | (t > duration_s - 0.25)] = 0.0
    for p_start, p_end in pauses:
        gate[(t >= p_start) & (t <= p_end)] = 0.0

    voiced = 0.22 * sig * env * gate
    room_noise = noise_level * rng.standard_normal(t.size)
    mixed = np.clip(voiced + room_noise, -0.99, 0.99)
    return (mixed * 32767.0).astype("<i2").tobytes()


if __name__ == "__main__":
    import json

    print("=== vocal_dsp.py Self-Test (Pure NumPy, 24 kHz PCM16) ===\n")

    # 1. Clean conversational-like synthetic speech
    clean_pcm = _synth_voice(f0_base=130.0, syllable_hz=4.0, harmonic_rolloff=1.2, noise_level=0.002)
    clean = extract_vocal_biometrics(clean_pcm, sample_rate=24000)
    print("1) Clean voiced speech:", json.dumps(clean, indent=2))
    assert clean["baseline_eligible"] is True, "Clean 4.5s speech should be baseline_eligible"
    assert clean["f0_median_hz"] is not None and abs(clean["f0_median_hz"] - 130.0) < 4.5, f"F0 off: {clean['f0_median_hz']}"
    assert clean["f0_iqr_st"] is not None and clean["f0_iqr_st"] > 0.8, f"F0 IQR too low: {clean['f0_iqr_st']}"
    assert clean["pause_ratio"] is not None and 0.15 <= clean["pause_ratio"] <= 0.35, f"Pause ratio off: {clean['pause_ratio']}"
    assert clean["articulation_rate_sps"] is not None and 3.0 <= clean["articulation_rate_sps"] <= 5.2, f"Tempo off: {clean['articulation_rate_sps']}"
    assert clean["cpps_db"] is not None and clean["cpps_db"] > 10.0, f"CPPS too low for clean voice: {clean['cpps_db']}"

    # 2. Breathy / hoarse (high additive noise during speech) -> CPPS should drop
    breathy_pcm = _synth_voice(f0_base=130.0, harmonic_rolloff=1.2, noise_level=0.045)
    breathy = extract_vocal_biometrics(breathy_pcm, sample_rate=24000)
    print(f"\n2) Breathy/noisy speech: cpps_db={breathy['cpps_db']} dB (clean was {clean['cpps_db']} dB), snr={breathy['snr_est_db']} dB")
    assert breathy["cpps_db"] is not None and breathy["cpps_db"] < clean["cpps_db"] - 2.0, (
        f"Expected CPPS drop for breathy voice: clean={clean['cpps_db']} vs breathy={breathy['cpps_db']}"
    )

    # 3. Pressed/bright vs soft/damped spectral tilt
    bright_pcm = _synth_voice(harmonic_rolloff=0.55, noise_level=0.002)
    damped_pcm = _synth_voice(harmonic_rolloff=2.10, noise_level=0.002)
    bright = extract_vocal_biometrics(bright_pcm, sample_rate=24000)
    damped = extract_vocal_biometrics(damped_pcm, sample_rate=24000)
    print(f"3) Spectral tilt check: bright={bright['spectral_tilt_db']} dB > damped={damped['spectral_tilt_db']} dB")
    assert bright["spectral_tilt_db"] is not None and damped["spectral_tilt_db"] is not None
    assert bright["spectral_tilt_db"] > damped["spectral_tilt_db"] + 6.0, "Bright voice must have higher alpha ratio"

    # 4. Short phatic turn ("okay", 0.6s) -> gated out of baseline
    short_pcm = _synth_voice(duration_s=0.6, pauses=(), noise_level=0.002)
    short = extract_vocal_biometrics(short_pcm, sample_rate=24000)
    print(f"4) Short phatic turn (0.6s): voiced_s={short['voiced_s']}, baseline_eligible={short['baseline_eligible']}")
    assert short["baseline_eligible"] is False, "Short utterance must not pollute baseline"

    # 5. Pure room noise -> safe, zero crashes, not eligible
    rng = np.random.default_rng(7)
    noise_pcm = (0.003 * rng.standard_normal(24000 * 2) * 32767.0).astype("<i2").tobytes()
    noise = extract_vocal_biometrics(noise_pcm, sample_rate=24000)
    print(f"5) Pure room noise: voiced_s={noise['voiced_s']}, baseline_eligible={noise['baseline_eligible']}")
    assert noise["baseline_eligible"] is False and noise["voiced_s"] == 0.0

    # 6. Warm-cache latency check
    warm = extract_vocal_biometrics(clean_pcm, sample_rate=24000)
    print(f"\nALL ASSERTIONS PASSED (cold={clean['dsp_ms']} ms, warm={warm['dsp_ms']} ms)")