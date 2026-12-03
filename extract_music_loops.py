#!/home/leo/code/Essentia-to-Metadata/venv/bin/python
"""
Seamless music loop extractor: beat_this bar grid + Essentia analysis.

Pipeline per track:
  - Bar grid: beat_this downbeats (<stem>.beats, auto-generated if missing);
    Essentia RhythmExtractor2013 + BeatsLoudness phase as fallback.
  - Candidates start only on bar 1 and span 2/4/8 bars (8/16/32 beats).
  - Bar-synchronous features: tuning-corrected 4096-pt HPCP, z-scored MFCC[1:]
    and mel-band energies -> bar self-similarity matrix.
  - Structure: Foote novelty on the bar SSM -> section boundaries; loops are
    rewarded for starting on 4-bar phrases from a boundary and penalised for
    crossing one.
  - Loopability: chord/timbre repetition of the loop vs its neighbours, seam
    similarity, and multi-band onset-envelope repetition at 1.45 ms resolution,
    which also yields the true repeat period used for the cut (removes
    beat-tracker jitter from the loop length).
  - Diverse selection (MMR on z-scored bar features), non-overlapping.
  - Per-loop key (KeyExtractor, tuning-corrected); weakly tonal loops -> 'nokey'.
  - Onset-snapped start, zero-crossing/x-corr end, wrap-around crossfade,
    WAV with `smpl` + `acid` chunks.

Steps run by main():
  1. Discover audio files in the input path.
  2. beat_this: reuse <beats-dir>/<stem>.beats or a <song>.beats sidecar next to
     the audio, else run the beat_this CLI on all
     missing files at once (CPU); undecodable files are retried through an
     ffmpeg WAV; anything still missing uses the Essentia grid.
  3. Per track (parallel): load audio, grid, tuning, onset envelope, bar
     features, score + select loops, trim, key, write WAV (+ previews).
  4. Write loops_manifest.json (config, beat-map stats, per-loop scores).

Usage (Essentia venv runs this script; beat_this runs in its own venv):
  ~/code/Essentia-to-Metadata/venv/bin/python extract_music_loops.py \
      apps/loop-extractor/songs -o "apps/loop-extractor/extracted loops v2" \
      --top-n 6 --audition-reps 2 --workers 3
  # beat maps default to <output>/beats; beat_this CLI defaults to
  # ~/code/beat_this/.venv/bin/beat_this (override with --beat-this-cmd).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Suppress verbose TensorFlow / Essentia startup logs before importing essentia
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

try:
    import essentia
    import essentia.standard as es
except ImportError as exc:
    sys.stderr.write(
        "ERROR: Could not import 'essentia'.\n"
        "Run this script with the Essentia virtualenv, e.g.:\n"
        "  ~/code/Essentia-to-Metadata/venv/bin/python extract_music_loops.py ...\n"
        f"Details: {exc}\n"
    )
    sys.exit(1)

essentia.log.infoActive = False
essentia.log.warningActive = False

AUDIO_EXTENSIONS = {
    ".wav",
    ".flac",
    ".mp3",
    ".ogg",
    ".m4a",
    ".aac",
    ".aiff",
    ".aif",
    ".opus",
    ".wma",
    ".wv",
}

ANALYSIS_SR = 44100.0
FRAME_SIZE = 2048
HOP_SIZE = 1024

KEY_TO_MIDI = {
    "C": 60,
    "C#": 61,
    "Db": 61,
    "D": 62,
    "D#": 63,
    "Eb": 63,
    "E": 64,
    "F": 65,
    "F#": 66,
    "Gb": 66,
    "G": 67,
    "G#": 68,
    "Ab": 68,
    "A": 69,
    "A#": 70,
    "Bb": 70,
    "B": 71,
}


@dataclass
class LoopCandidate:
    start_bar: int
    num_beats: int
    start_sec: float
    end_sec: float  # grid end (bar boundary)
    period_sec: float  # audio-refined repeat period (used for the cut)
    total_score: float
    rhythm_repetition: float
    harmonic_repetition: float
    seam_continuity: float
    phrase_alignment: float
    phrase_aligned: bool
    feature_signature: Optional[np.ndarray] = None


@dataclass
class ExtractedLoopMeta:
    source_file: str
    output_file: str
    preview_file: Optional[str]
    loop_index: int
    num_beats: int
    bpm: float
    track_bpm: float
    grid_source: str
    start_bar: int
    phrase_aligned: bool
    key: str
    scale: str
    key_strength: float
    loop_key: str
    loop_key_strength: float
    tuning_hz: float
    start_sec: float
    end_sec: float
    duration_sec: float
    sample_rate: int
    num_samples: int
    start_sample: int
    end_sample: int
    bit_depth: int
    integrated_lufs: float
    peak_dbfs: float
    seam_discontinuity_db: float
    scores: Dict[str, float]


# ---------------------------------------------------------------------------
# Math & DSP helpers
# ---------------------------------------------------------------------------


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^\w\-.]+", "_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "track"


def format_key_tag(key: str, scale: str) -> str:
    key_clean = key.replace("#", "s")
    if scale.lower().startswith("min"):
        return f"{key_clean}m"
    return key_clean


def intervals_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    """Return overlap duration in seconds between [a0, a1] and [b0, b1]."""
    return max(0.0, min(a1, b1) - max(a0, b0))


def normalize_stereo(
    audio: np.ndarray,
    sr: int,
    mode: str,
    target_peak_db: float,
    target_lufs: float,
) -> Tuple[np.ndarray, float, float]:
    """Optionally normalize stereo audio and return (audio, lufs, peak_dbfs)."""
    out = audio.astype(np.float32, copy=True)

    # Measure EBU R128 loudness (needs >= 0.4s stereo)
    lufs = _measure_lufs(out, sr)

    if mode == "lufs" and math.isfinite(lufs) and lufs > -70.0:
        gain_db = target_lufs - lufs
        gain = 10.0 ** (gain_db / 20.0)
        out *= gain
        # Safety true-peak ceiling at -0.5 dBFS
        peak = float(np.max(np.abs(out)))
        ceiling = 10.0 ** (-0.5 / 20.0)
        if peak > ceiling and peak > 1e-12:
            out *= ceiling / peak
        lufs = _measure_lufs(out, sr)
    elif mode == "peak":
        peak = float(np.max(np.abs(out)))
        if peak > 1e-12:
            target_lin = 10.0 ** (target_peak_db / 20.0)
            out *= target_lin / peak
            lufs = _measure_lufs(out, sr)

    peak = float(np.max(np.abs(out)))
    peak_dbfs = 20.0 * math.log10(peak) if peak > 1e-12 else -120.0
    return out, lufs, peak_dbfs


def _measure_lufs(stereo: np.ndarray, sr: int) -> float:
    try:
        ebur = es.LoudnessEBUR128(sampleRate=float(sr))
        _, _, integrated, _ = ebur(stereo.astype(np.float32))
        return float(integrated)
    except Exception:
        rms = float(np.sqrt(np.mean(stereo**2) + 1e-12))
        return 20.0 * math.log10(rms)


# ---------------------------------------------------------------------------
# RIFF WAV writer with embedded `smpl` and `acid` loop chunks
# ---------------------------------------------------------------------------


def write_loop_wav(
    path: Path,
    stereo: np.ndarray,
    sample_rate: int,
    bit_depth: int,
    bpm: float,
    num_beats: int,
    key: str,
) -> None:
    """
    Write stereo WAV (16-bit PCM, 24-bit PCM, or 32-bit float) with embedded
    RIFF `smpl` (sampler loop points) and `acid` (DAW tempo/beats) chunks.
    """
    if stereo.ndim == 1:
        stereo = np.stack([stereo, stereo], axis=1)
    num_frames, num_channels = stereo.shape
    clipped = np.clip(stereo, -1.0, 1.0)

    if bit_depth == 16:
        audio_format = 1  # PCM
        bytes_per_sample = 2
        pcm = np.round(clipped * 32767.0).astype("<i2")
        data_bytes = pcm.tobytes()
    elif bit_depth == 24:
        audio_format = 1  # PCM
        bytes_per_sample = 3
        scaled = np.round(clipped * 8388607.0).astype("<i4")
        # Pack little-endian 24-bit from int32
        raw = scaled.view(np.uint8).reshape(-1, 4)[:, :3]
        data_bytes = raw.tobytes()
    elif bit_depth == 32:
        audio_format = 3  # IEEE float
        bytes_per_sample = 4
        data_bytes = clipped.astype("<f4").tobytes()
    else:
        raise ValueError(f"Unsupported bit depth: {bit_depth}")

    block_align = num_channels * bytes_per_sample
    byte_rate = sample_rate * block_align

    fmt_chunk = struct.pack(
        "<4sIHHIIHH",
        b"fmt ",
        16,
        audio_format,
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bit_depth,
    )

    data_pad = b"\x00" if (len(data_bytes) % 2 == 1) else b""
    data_chunk = struct.pack("<4sI", b"data", len(data_bytes)) + data_bytes + data_pad

    # `smpl` chunk: 36-byte header + 24-byte loop entry = 60 bytes
    sample_period_ns = int(round(1e9 / float(sample_rate)))
    midi_unity_note = KEY_TO_MIDI.get(key, 60)
    smpl_payload = struct.pack(
        "<9I6I",
        0,  # manufacturer
        0,  # product
        sample_period_ns,  # sample period (ns)
        midi_unity_note,  # MIDI unity note
        0,  # MIDI pitch fraction
        0,  # SMPTE format
        0,  # SMPTE offset
        1,  # num sample loops
        0,  # sampler data
        # Loop 0:
        0,  # cue point ID
        0,  # type (0 = forward loop)
        0,  # start frame
        max(0, num_frames - 1),  # end frame (inclusive)
        0,  # fraction
        0,  # play count (0 = infinite)
    )
    smpl_chunk = struct.pack("<4sI", b"smpl", len(smpl_payload)) + smpl_payload

    # `acid` chunk (24 bytes payload): recognized by REAPER, Ableton, FL, Acid, etc.
    # flags: 0x00 = loop (not one-shot), 0x02 = root note set, 0x04 = stretch, 0x08 = disk-based
    acid_flags = 0x00000002
    acid_payload = struct.pack(
        "<IHHfIHHf",
        acid_flags,
        midi_unity_note,  # root note
        0x8000,  # unknown1
        0.0,  # unknown2
        int(num_beats),  # number of beats
        4,  # meter denominator (4/4)
        4,  # meter numerator
        float(bpm),  # tempo
    )
    acid_chunk = struct.pack("<4sI", b"acid", len(acid_payload)) + acid_payload

    riff_body = b"WAVE" + fmt_chunk + data_chunk + smpl_chunk + acid_chunk
    riff_header = struct.pack("<4sI", b"RIFF", len(riff_body))

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(riff_header)
        f.write(riff_body)


# ---------------------------------------------------------------------------
# Essentia Audio Analysis
# ---------------------------------------------------------------------------


def load_audio_dual(filepath: Path) -> Tuple[np.ndarray, int, np.ndarray]:
    """
    Load audio with Essentia AudioLoader.
    Returns:
      - stereo: float32 array of shape (N, 2) at original sample rate
      - sample_rate: original integer sample rate
      - mono_44k: float32 1D array resampled to 44100 Hz for Essentia analysis
    """
    loader = es.AudioLoader(filename=str(filepath))
    audio, sr, num_channels, _md5, _bitrate, _codec = loader()
    sr_int = int(round(sr))

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        stereo = np.stack([arr, arr], axis=1)
    elif arr.shape[1] == 1:
        stereo = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] >= 2:
        stereo = arr[:, :2].copy()
    else:
        raise ValueError(f"Unexpected channel layout {arr.shape} in {filepath}")

    mono_orig = es.MonoMixer()(stereo, 2)
    if abs(sr - ANALYSIS_SR) > 1.0:
        mono_44k = es.Resample(
            inputSampleRate=float(sr), outputSampleRate=ANALYSIS_SR, quality=1
        )(mono_orig)
    else:
        mono_44k = mono_orig

    return stereo, sr_int, np.asarray(mono_44k, dtype=np.float32)


# ---------------------------------------------------------------------------
# Beat / bar grid: beat_this downbeats (preferred) or Essentia fallback
# ---------------------------------------------------------------------------

ENV_FRAME = 1024
ENV_HOP = 64  # 1.45 ms resolution for loop-period estimation
ENV_RATE = ANALYSIS_SR / ENV_HOP
# 3 onset bands (bin width 43 Hz @ N=1024): kick/bass, mids/snare/keys, hats/air
ENV_BANDS = ((1, 5), (5, 47), (47, ENV_FRAME // 2 + 1))
ENV_BAND_WEIGHTS = np.array([0.40, 0.30, 0.30], dtype=np.float64)


@dataclass
class BeatGrid:
    beats: np.ndarray  # beat times [s]
    downbeat_idx: np.ndarray  # indices into `beats` that are bar starts
    source: str  # "beat_this" or "essentia"
    qc_status: Optional[str] = None
    essentia_bpm: float = 0.0
    essentia_confidence: float = 0.0


def load_beat_this_grid(beats_path: Path) -> Optional[BeatGrid]:
    """Read a beat_this .beats TSV (time, beat-number; 1 = downbeat) and its .qc.json."""
    if not beats_path.exists():
        return None
    try:
        data = np.loadtxt(beats_path, ndmin=2)
    except Exception:
        return None
    if data.shape[0] < 16 or data.shape[1] < 2:
        return None
    beats = data[:, 0].astype(np.float64)
    nums = data[:, 1].astype(int)
    down = np.flatnonzero(nums == 1)
    if len(down) < 4:
        return None
    qc_status = None
    qc_file = beats_path.with_suffix(".qc.json")
    if qc_file.exists():
        try:
            qc_status = json.loads(qc_file.read_text()).get("status")
        except Exception:
            pass
    return BeatGrid(beats=beats, downbeat_idx=down, source="beat_this", qc_status=qc_status)


def essentia_grid(mono_44k: np.ndarray, min_bpm: int, max_bpm: int) -> BeatGrid:
    """Fallback grid: RhythmExtractor2013 ticks + low-band-accent downbeat phase."""
    bpm, ticks, conf, _est, _int = es.RhythmExtractor2013(
        method="multifeature", minTempo=min_bpm, maxTempo=max_bpm
    )(mono_44k)
    ticks = np.asarray(ticks, dtype=np.float64)
    phase = 0
    if len(ticks) >= 16:
        ibi = float(np.median(np.diff(ticks)))
        try:
            loud, ratios = es.BeatsLoudness(
                beats=ticks.astype(np.float32).tolist(),
                sampleRate=ANALYSIS_SR,
                beatDuration=min(0.05, ibi * 0.2),
                beatWindowDuration=min(0.15, ibi * 0.5),
            )(mono_44k)
            loud = np.asarray(loud, dtype=np.float64)
            low = np.asarray(ratios, dtype=np.float64)[:, 0]  # 0-200 Hz share
            accent = loud / (np.percentile(loud, 90) + 1e-9) * (0.4 + 0.6 * low)
            phase = int(np.argmax([accent[p::4].mean() for p in range(4)]))
        except Exception:
            pass
    return BeatGrid(
        beats=ticks,
        downbeat_idx=np.arange(phase, len(ticks), 4),
        source="essentia",
        essentia_bpm=float(bpm),
        essentia_confidence=float(conf),
    )


# ---------------------------------------------------------------------------
# Features: high-res multi-band onset envelope + bar-synchronous descriptors
# ---------------------------------------------------------------------------


def compute_onset_envelope(mono_44k: np.ndarray) -> np.ndarray:
    """(T, 3) log-spectral-flux per band at ENV_RATE (~689 Hz). Chunked: low RAM."""
    from numpy.lib.stride_tricks import sliding_window_view

    win = np.hanning(ENV_FRAME).astype(np.float32)
    frames = sliding_window_view(mono_44k, ENV_FRAME)[::ENV_HOP]
    out: List[np.ndarray] = []
    prev = None
    for c in range(0, len(frames), 2048):
        spec = np.log1p(100.0 * np.abs(np.fft.rfft(frames[c : c + 2048] * win, axis=1)))
        spec = spec.astype(np.float32)
        stacked = np.vstack([spec[:1] if prev is None else prev, spec])
        flux = np.maximum(0.0, np.diff(stacked, axis=0))
        out.append(np.stack([flux[:, a:b].sum(1) for a, b in ENV_BANDS], axis=1))
        prev = spec[-1:]
    env = np.concatenate(out)
    # ~15 ms Hann smoothing: tolerant of live-drummer micro-timing / swing while the
    # correlation peak (parabolically interpolated) still resolves the period sub-ms.
    k = np.hanning(int(0.015 * ENV_RATE) | 1)
    k /= k.sum()
    env = np.stack([np.convolve(env[:, i], k, mode="same") for i in range(env.shape[1])], 1)
    return env.astype(np.float32)


def compute_bar_features(
    mono_44k: np.ndarray, bar_times: np.ndarray, tuning_hz: float
) -> Dict[str, np.ndarray]:
    """
    Bar-synchronous HPCP (tuning-corrected, 4096-pt for bass resolution),
    MFCC[1:] and 3 mel-band log energies, plus bar RMS. Timbre features are
    z-scored per track so cosine similarity actually discriminates
    (raw MFCC cosine is ~0.99 between unrelated songs because of MFCC[0]).
    """
    fsize, hop = 4096, 2048
    frame_rate = ANALYSIS_SR / hop
    windowing = es.Windowing(type="blackmanharris62")
    spectrum = es.Spectrum(size=fsize)
    peaks = es.SpectralPeaks(
        orderBy="magnitude", magnitudeThreshold=1e-4, maxPeaks=100,
        minFrequency=40.0, maxFrequency=5000.0, sampleRate=ANALYSIS_SR,
    )
    hpcp_algo = es.HPCP(
        size=12, referenceFrequency=tuning_hz, minFrequency=40.0, maxFrequency=5000.0,
        normalized="unitMax", sampleRate=ANALYSIS_SR,
    )
    mfcc_algo = es.MFCC(inputSize=fsize // 2 + 1, numberCoefficients=13, sampleRate=ANALYSIS_SR)
    H, M, B, R = [], [], [], []
    for frame in es.FrameGenerator(mono_44k, frameSize=fsize, hopSize=hop, startFromZero=True):
        spec = spectrum(windowing(frame))
        H.append(hpcp_algo(*peaks(spec)))
        bands, mfcc = mfcc_algo(spec)
        M.append(mfcc[1:])
        lb = np.log10(np.asarray(bands) + 1e-10)
        B.append([lb[:8].mean(), lb[8:24].mean(), lb[24:].mean()])
        R.append(float(np.sqrt(np.mean(frame**2))))
    H, M, B, R = (np.asarray(a, dtype=np.float64) for a in (H, M, B, R))

    nb = len(bar_times) - 1
    bh, bt, br = np.zeros((nb, 12)), np.zeros((nb, 15)), np.zeros(nb)
    for i in range(nb):
        f0 = int(np.clip(round(bar_times[i] * frame_rate), 0, len(H) - 1))
        f1 = int(np.clip(round(bar_times[i + 1] * frame_rate), f0 + 1, len(H)))
        bh[i] = H[f0:f1].mean(0)
        bt[i] = np.concatenate([M[f0:f1].mean(0), B[f0:f1].mean(0)])
        br[i] = R[f0:f1].mean()
    bt = (bt - bt.mean(0)) / (bt.std(0) + 1e-9)
    bh_c = bh - bh.mean(0)  # centre chroma so "same key everywhere" doesn't saturate cosine
    unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    return {"hpcp": unit(bh_c), "timbre": unit(bt), "rms": br}


def bar_similarity(feats: Dict[str, np.ndarray]) -> np.ndarray:
    return 0.5 * (feats["hpcp"] @ feats["hpcp"].T) + 0.5 * (feats["timbre"] @ feats["timbre"].T)


def bar_novelty(ssm: np.ndarray, half: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Foote checkerboard novelty on the bar SSM; returns (novelty in [0,1], peak bars)."""
    n = ssm.shape[0]
    g = np.exp(-0.5 * (np.linspace(-1, 1, 2 * half) / 0.5) ** 2)
    kern = np.outer(g, g) * np.kron([[1, -1], [-1, 1]], np.ones((half, half)))
    nov = np.zeros(n)
    for b in range(half, n - half + 1):
        nov[b] = float(np.sum(kern * ssm[b - half : b + half, b - half : b + half]))
    nov = np.maximum(nov, 0.0)
    nov = nov / (nov.max() + 1e-9)
    thr = nov.mean() + 0.5 * nov.std()
    peaks = [
        b for b in range(1, n - 1)
        if nov[b] >= thr and nov[b] == nov[max(0, b - 2) : b + 3].max()
    ]
    return nov, np.asarray(peaks, dtype=int)


def estimate_loop_period(
    env: np.ndarray, start_sec: float, nominal_sec: float
) -> Tuple[float, float, bool]:
    """
    Find the true repeat period P near `nominal_sec` by maximising multi-band
    onset-envelope correlation of the loop window with the audio one period
    later (and one period earlier). Returns (period_sec, repetition_corr, at_edge).
    This removes beat-tracker jitter (beat_this: 20 ms frames, Essentia: 11.6 ms)
    from the loop length, which is what makes a loop groove when repeated.
    """
    s = int(round(start_sec * ENV_RATE))
    n = int(round(nominal_sec * ENV_RATE))
    r = int(round(max(0.040, 0.015 * nominal_sec) * ENV_RATE))
    T = env.shape[0]
    if s < 0 or n < 32 or s + n > T:
        return nominal_sec, 0.0, True
    zs = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-6)
    A = zs(env[s : s + n])
    lags = np.arange(-r, r + 1)
    corr = np.full(len(lags), -1.0)
    for k, d in enumerate(lags):
        P = n + d
        vals = []
        if s + P + n <= T:
            vals.append(np.mean(A * zs(env[s + P : s + P + n]), axis=0) @ ENV_BAND_WEIGHTS)
        if s - P >= 0:
            vals.append(np.mean(A * zs(env[s - P : s - P + n]), axis=0) @ ENV_BAND_WEIGHTS)
        if vals:
            corr[k] = float(np.mean(vals))
    k = int(np.argmax(corr))
    off = 0.0
    if 0 < k < len(corr) - 1:
        y0, y1, y2 = corr[k - 1], corr[k], corr[k + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
    period = (n + lags[k] + off) / ENV_RATE
    return float(period), float(corr[k]), k in (0, len(corr) - 1)


# ---------------------------------------------------------------------------
# Candidate scoring (bar-aligned) & diverse selection
# ---------------------------------------------------------------------------


def generate_and_score_candidates(
    grid: BeatGrid,
    env: np.ndarray,
    feats: Dict[str, np.ndarray],
    duration_sec: float,
    allowed_beats: Sequence[int],
    top_n: int,
    xfade_ms: float,
    min_repetition: float = 0.15,
) -> List[LoopCandidate]:
    beats = grid.beats
    bar_times = beats[grid.downbeat_idx]
    nb = len(bar_times) - 1
    ssm = bar_similarity(feats)
    nov, peaks = bar_novelty(ssm)
    rms = feats["rms"]
    loud_floor = 0.25 * float(np.percentile(rms, 75))
    min_pre = max(0.03, (xfade_ms + 10.0) / 1000.0)

    # A bar is usable only if the next downbeat is exactly 4 beats later and the
    # beats inside are regular (rejects phase breaks / doubled / missing beats in
    # unfixed beat_this output, which otherwise create 1-3 beat "bars").
    d_idx = grid.downbeat_idx
    ibi = np.diff(beats)
    med_ibi = float(np.median(ibi))
    bar_ok = np.array(
        [
            d_idx[i + 1] - d_idx[i] == 4
            and np.all(np.abs(ibi[d_idx[i] : d_idx[i] + 4] / med_ibi - 1.0) < 0.15)
            for i in range(nb)
        ],
        dtype=bool,
    )
    length_prior = {8: 0.94, 16: 1.0, 32: 0.98}

    cands: List[LoopCandidate] = []
    for b in range(1, nb):  # bar 0 has no lead-in bar for the seam/crossfade context
        for L in allowed_beats:
            K = L // 4  # bars
            if b + K > nb or not bar_ok[b : b + K].all():
                continue
            start, end = float(bar_times[b]), float(bar_times[b + K])
            if start < min_pre or end > duration_sec - 0.05:
                continue
            if float(rms[b : b + K].mean()) < loud_floor:
                continue  # silence / near-silent break

            # Bar-level repetition of chords+timbre: loop vs the next & previous K bars
            pairs = [(b + j, b + K + j) for j in range(K) if b + K + j < nb]
            pairs += [(b - K + j, b + j) for j in range(K) if b - K + j >= 0]
            harm_rep = float(np.mean([ssm[i, j] for i, j in pairs])) if pairs else 0.0

            # Seam: restart bar vs natural continuation, and the approach into it
            seam_terms = []
            if b + K < nb:
                seam_terms.append(ssm[b, b + K])
            if b >= 1:
                seam_terms.append(ssm[b - 1, b + K - 1])
            seam = float(np.mean(seam_terms)) if seam_terms else 0.0

            # Phrase: start on a 4-bar (2-bar for 8-beat loops) grid counted from the
            # last structural boundary; reward section starts; punish crossing one.
            prev_pk = peaks[peaks <= b]
            ref = int(prev_pk[-1]) if len(prev_pk) else 0
            unit = 2 if K <= 2 else 4
            aligned = 1.0 if (b - ref) % unit == 0 else 0.0
            crosses = bool(np.any((peaks > b) & (peaks < b + K)))
            phrase = 0.55 * aligned + 0.25 * float(nov[b]) + 0.20 * (0.0 if crosses else 1.0)

            pre = length_prior.get(L, 0.95) * (0.45 * harm_rep + 0.25 * seam + 0.30 * phrase)
            sig = np.concatenate(
                [feats["hpcp"][b : b + K].mean(0), feats["timbre"][b : b + K].mean(0)]
            )
            cands.append(
                LoopCandidate(
                    start_bar=b, num_beats=L, start_sec=start, end_sec=end,
                    period_sec=end - start, total_score=pre, rhythm_repetition=0.0,
                    harmonic_repetition=harm_rep, seam_continuity=seam,
                    phrase_alignment=phrase, phrase_aligned=bool(aligned),
                    feature_signature=sig / (np.linalg.norm(sig) + 1e-9),
                )
            )
    if not cands:
        return []

    # Expensive step only on the shortlist: true repeat period + rhythmic repetition
    cands.sort(key=lambda c: c.total_score, reverse=True)
    shortlist = cands[: max(60, top_n * 15)]
    for c in shortlist:
        period, rep, at_edge = estimate_loop_period(env, c.start_sec, c.end_sec - c.start_sec)
        c.period_sec = period
        c.rhythm_repetition = max(0.0, rep)
        score = (
            0.45 * c.rhythm_repetition
            + 0.25 * max(0.0, c.harmonic_repetition)
            + 0.15 * max(0.0, c.seam_continuity)
            + 0.15 * c.phrase_alignment
        )
        prior = length_prior.get(c.num_beats, 0.95)
        c.total_score = prior * score * (0.8 if at_edge else 1.0)  # edge: grid != audio

    # Diverse selection (MMR): no overlap, penalise sounding like an already-chosen loop
    selected: List[LoopCandidate] = []
    # Quality gate: audio one period later must actually repeat the loop
    pool = [c for c in shortlist if c.rhythm_repetition >= min_repetition]
    while len(selected) < top_n and pool:
        best, best_adj = None, -1e9
        for c in pool:
            if any(intervals_overlap(c.start_sec, c.end_sec, s.start_sec, s.end_sec) > 0 for s in selected):
                continue
            adj = c.total_score
            if selected:
                max_sim = max(float(np.dot(c.feature_signature, s.feature_signature)) for s in selected)
                adj -= 0.30 * max(0.0, max_sim)
                if all(c.num_beats != s.num_beats for s in selected):
                    adj += 0.02
            if adj > best_adj:
                best, best_adj = c, adj
        if best is None:
            break
        selected.append(best)
        pool.remove(best)
    selected.sort(key=lambda c: c.start_sec)
    return selected


# ---------------------------------------------------------------------------
# Precision Seamless Trimming & Pre-Roll Wrap-Around Crossfade
# ---------------------------------------------------------------------------


def _find_nearest_zero_crossing(
    mono: np.ndarray, center: int, radius: int, prefer_rising: Optional[bool] = None
) -> int:
    """Find the cleanest zero-crossing index near `center` within +/- `radius`."""
    lo = max(1, center - radius)
    hi = min(len(mono) - 1, center + radius)
    if lo >= hi:
        return int(np.clip(center, 0, len(mono) - 1))

    best_idx = center
    best_cost = float("inf")

    for i in range(lo, hi):
        prev_v = mono[i - 1]
        curr_v = mono[i]
        is_zc = (prev_v <= 0.0 < curr_v) or (prev_v >= 0.0 > curr_v)
        if not is_zc:
            continue
        rising = curr_v > prev_v
        if prefer_rising is not None and rising != prefer_rising:
            continue
        # Prefer close to center and minimal amplitude at crossing
        cost = abs(i - center) * 0.001 + abs(float(curr_v))
        if cost < best_cost:
            best_cost = cost
            best_idx = i

    if best_cost < float("inf"):
        return best_idx

    # Fallback: minimum absolute amplitude in window
    sub = np.abs(mono[lo : hi + 1])
    return lo + int(np.argmin(sub))


def trim_seamless_loop(
    stereo: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    onsets_sec: np.ndarray,
    xfade_ms: float,
) -> Tuple[np.ndarray, int, int, float]:
    """
    Precision-trim a seamless stereo loop:
      1. Snap start_sec to nearest SuperFlux transient onset within +/-25ms, then
         step back ~2.5ms to a clean pre-attack zero crossing so Beat 1's punch
         is 100% preserved.
      2. Refine end_sample within +/-12ms around expected rhythmic end using
         normalized waveform cross-correlation between post-loop audio and
         loop-start audio, weighted toward rhythmic accuracy.
      3. Fine-snap end_sample (+/-1.5ms) to matching zero-crossing polarity.
      4. Apply an equal-power pre-roll wrap-around micro-crossfade: blend the
         exact pre-start tail (`audio[start - xfade : start]`) into the final
         `xfade_ms` of the loop, leaving Beat 1 completely untouched while
         guaranteeing continuous waveform & derivative across the wrap seam.

    Returns: (loop_stereo, start_sample, end_sample, seam_discontinuity_db)
    """
    n_total = stereo.shape[0]
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])

    # 1. Onset-aware start alignment (pre-attack cushion)
    refined_start_sec = start_sec
    if len(onsets_sec) > 0:
        diffs = np.abs(onsets_sec - start_sec)
        nearest_idx = int(np.argmin(diffs))
        if diffs[nearest_idx] <= 0.025:
            # Step 2.5ms before the detected onset peak to keep full transient attack
            refined_start_sec = max(0.0, float(onsets_sec[nearest_idx]) - 0.0025)

    approx_start = int(round(refined_start_sec * sr))
    zc_radius_start = max(8, int(round(0.002 * sr)))  # +/-2ms
    start_sample = _find_nearest_zero_crossing(
        mono, approx_start, zc_radius_start, prefer_rising=True
    )

    # Preserve exact beat-grid duration from refined start
    grid_dur_samples = int(round((end_sec - start_sec) * sr))
    expected_end = min(n_total - 1, start_sample + grid_dur_samples)

    # 2. Waveform cross-correlation refinement around expected_end (+/-12ms)
    search_rad = int(round(0.012 * sr))
    corr_win = int(round(0.015 * sr))  # 15ms comparison window
    ref_win = mono[start_sample : min(n_total, start_sample + corr_win)]
    ref_norm = float(np.linalg.norm(ref_win))

    best_end = expected_end
    if len(ref_win) == corr_win and ref_norm > 1e-6:
        lo = max(start_sample + int(0.5 * sr), expected_end - search_rad)
        hi = min(n_total - corr_win - 1, expected_end + search_rad)
        if lo < hi:
            # Coarse-to-fine step (step=4 samples then step=1 around best)
            best_obj = -1e9
            coarse_best = expected_end
            for cand in range(lo, hi + 1, 4):
                seg = mono[cand : cand + corr_win]
                seg_norm = float(np.linalg.norm(seg))
                corr = (
                    float(np.dot(ref_win, seg)) / (ref_norm * seg_norm + 1e-9)
                    if seg_norm > 1e-6
                    else 0.0
                )
                # Gentle quadratic penalty for drifting away from exact beat grid
                drift = (cand - expected_end) / float(search_rad)
                obj = corr - 0.20 * (drift * drift)
                if obj > best_obj:
                    best_obj = obj
                    coarse_best = cand

            fine_lo = max(lo, coarse_best - 6)
            fine_hi = min(hi, coarse_best + 6)
            best_obj = -1e9
            for cand in range(fine_lo, fine_hi + 1):
                seg = mono[cand : cand + corr_win]
                seg_norm = float(np.linalg.norm(seg))
                corr = (
                    float(np.dot(ref_win, seg)) / (ref_norm * seg_norm + 1e-9)
                    if seg_norm > 1e-6
                    else 0.0
                )
                drift = (cand - expected_end) / float(search_rad)
                obj = corr - 0.20 * (drift * drift)
                if obj > best_obj:
                    best_obj = obj
                    best_end = cand

    # 3. Fine zero-crossing polarity snap (+/-1.5ms)
    start_rising = (
        bool(mono[start_sample] >= mono[start_sample - 1])
        if start_sample > 0
        else True
    )
    zc_radius_end = max(4, int(round(0.0015 * sr)))
    end_sample = _find_nearest_zero_crossing(
        mono, best_end, zc_radius_end, prefer_rising=start_rising
    )
    end_sample = max(start_sample + int(0.25 * sr), min(n_total, end_sample))

    loop = stereo[start_sample:end_sample].copy()

    # 4. Pre-roll equal-power wrap-around micro-crossfade
    xfade_samples = int(round((xfade_ms / 1000.0) * sr))
    xfade_samples = min(xfade_samples, start_sample, loop.shape[0] // 8)
    if xfade_samples >= 8:
        pre_start = stereo[start_sample - xfade_samples : start_sample]
        t = np.linspace(0.0, 0.5 * math.pi, xfade_samples, dtype=np.float32)
        fade_out = np.cos(t)[:, None]
        fade_in = np.sin(t)[:, None]
        loop[-xfade_samples:] = (
            fade_out * loop[-xfade_samples:] + fade_in * pre_start
        )

    # Measure seam discontinuity (max stereo jump from last sample to first sample)
    seam_jump = float(np.max(np.abs(loop[0] - loop[-1])))
    seam_disc_db = 20.0 * math.log10(seam_jump) if seam_jump > 1e-12 else -120.0

    return loop, int(start_sample), int(end_sample), float(seam_disc_db)


# ---------------------------------------------------------------------------
# Per-Track Processing
# ---------------------------------------------------------------------------


def process_track(
    input_file: Path,
    input_root: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> Dict[str, object]:
    t_start = time.perf_counter()
    rel_parent = (
        input_file.parent.relative_to(input_root)
        if args.mirror_dirs and input_root.is_dir()
        else Path(".")
    )
    track_out_dir = output_dir / rel_parent
    track_stem = sanitize_filename(input_file.stem)

    if args.skip_existing and track_out_dir.exists():
        existing = list(track_out_dir.glob(f"{track_stem}__*b_loop*.wav"))
        if len(existing) >= args.top_n:
            return {
                "source_file": str(input_file),
                "status": "skipped",
                "loops": [],
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
            }

    try:
        stereo, sr, mono_44k = load_audio_dual(input_file)
    except Exception as exc:
        return {
            "source_file": str(input_file),
            "status": "error",
            "error": f"Audio load failed: {exc}",
            "loops": [],
        }

    duration_sec = stereo.shape[0] / float(sr)
    if duration_sec < 4.0:
        return {
            "source_file": str(input_file),
            "status": "skipped_short",
            "error": f"Track too short ({duration_sec:.2f}s)",
            "loops": [],
        }

    # 1. Bar grid: beat_this downbeats when available, Essentia otherwise
    grid = None
    if args.beats_dir is not None:
        grid = load_beat_this_grid(Path(args.beats_dir) / f"{input_file.stem}.beats")
    if grid is None:
        grid = essentia_grid(mono_44k, args.min_bpm, args.max_bpm)
    if len(grid.downbeat_idx) < max(args.beats) // 4 + 2:
        return {
            "source_file": str(input_file),
            "status": "no_beats",
            "error": f"Insufficient bars from {grid.source} ({len(grid.downbeat_idx)})",
            "loops": [],
        }
    ibis = np.diff(grid.beats)
    med = float(np.median(ibis))
    track_bpm = 60.0 / float(np.mean(ibis[np.abs(ibis - med) < 0.15 * med]))

    # 2. Tuning (old records are often off A440), onset envelope, bar features
    tuning_hz = 440.0
    try:
        tf = np.asarray(es.TuningFrequencyExtractor()(mono_44k), dtype=np.float64)
        tf = tf[(tf > 415.0) & (tf < 466.0)]
        if len(tf):
            tuning_hz = float(np.median(tf))
    except Exception:
        pass
    env = compute_onset_envelope(mono_44k)
    bar_times = grid.beats[grid.downbeat_idx]
    feats = compute_bar_features(mono_44k, bar_times, tuning_hz)

    selected = generate_and_score_candidates(
        grid=grid,
        env=env,
        feats=feats,
        duration_sec=duration_sec,
        allowed_beats=args.beats,
        top_n=args.top_n,
        xfade_ms=args.xfade_ms,
        min_repetition=args.min_repetition,
    )
    del env

    if not selected:
        return {
            "source_file": str(input_file),
            "status": "no_loops",
            "error": "No qualifying loop candidates passed quality filters",
            "loops": [],
        }

    onsets_sec = np.array([], dtype=np.float64)
    try:
        onsets_sec = np.asarray(
            es.SuperFluxExtractor(frameSize=2048, hopSize=256, sampleRate=ANALYSIS_SR)(mono_44k),
            dtype=np.float64,
        )
    except Exception:
        pass
    key_algo = es.KeyExtractor(
        profileType=args.key_profile, sampleRate=ANALYSIS_SR, tuningFrequency=tuning_hz
    )
    track_key, track_scale, track_key_strength = "C", "major", 0.0
    try:
        track_key, track_scale, track_key_strength = key_algo(mono_44k)
    except Exception:
        pass

    extracted_metas: List[Dict[str, object]] = []

    for idx, cand in enumerate(selected, start=1):
        loop_stereo, s_samp, e_samp, seam_disc_db = trim_seamless_loop(
            stereo=stereo,
            sr=sr,
            start_sec=cand.start_sec,
            end_sec=cand.start_sec + cand.period_sec,  # audio-refined period, not grid
            onsets_sec=onsets_sec,
            xfade_ms=args.xfade_ms,
        )

        actual_dur = loop_stereo.shape[0] / float(sr)
        exact_bpm = (60.0 * cand.num_beats) / actual_dur

        loop_stereo, loop_lufs, peak_dbfs = normalize_stereo(
            loop_stereo,
            sr=sr,
            mode=args.normalize,
            target_peak_db=args.target_peak,
            target_lufs=args.target_lufs,
        )

        # Name by the track key (short-loop key estimates drift to relative/modal
        # neighbours); the loop's own key is kept in the manifest. Loops with weak
        # tonality (drum breaks) are tagged 'nokey'.
        a0 = int(round(s_samp / float(sr) * ANALYSIS_SR))
        a1 = int(round(e_samp / float(sr) * ANALYSIS_SR))
        loop_key, loop_scale, loop_strength = track_key, track_scale, 0.0
        try:
            loop_key, loop_scale, loop_strength = key_algo(mono_44k[a0:a1])
        except Exception:
            pass
        key, scale, key_strength = track_key, track_scale, track_key_strength
        key_tag = (
            format_key_tag(key, scale) if loop_strength >= args.min_key_strength else "nokey"
        )

        bpm_str = f"{exact_bpm:.1f}"
        filename = (
            f"{track_stem}__{bpm_str}bpm_{key_tag}_{cand.num_beats}b_loop{idx}.wav"
        )
        out_path = track_out_dir / filename
        write_loop_wav(
            path=out_path,
            stereo=loop_stereo,
            sample_rate=sr,
            bit_depth=args.bit_depth,
            bpm=exact_bpm,
            num_beats=cand.num_beats,
            key=key,
        )

        preview_path_str: Optional[str] = None
        if args.audition_reps and args.audition_reps >= 2:
            preview_dir = track_out_dir / "previews"
            preview_name = f"{out_path.stem}__x{args.audition_reps}_preview.wav"
            preview_path = preview_dir / preview_name
            repeated = np.tile(loop_stereo, (args.audition_reps, 1))
            write_loop_wav(
                path=preview_path,
                stereo=repeated,
                sample_rate=sr,
                bit_depth=args.bit_depth,
                bpm=exact_bpm,
                num_beats=cand.num_beats * args.audition_reps,
                key=key,
            )
            preview_path_str = str(preview_path)

        meta = ExtractedLoopMeta(
            source_file=str(input_file),
            output_file=str(out_path),
            preview_file=preview_path_str,
            loop_index=idx,
            num_beats=cand.num_beats,
            bpm=round(exact_bpm, 2),
            track_bpm=round(track_bpm, 2),
            grid_source=grid.source,
            start_bar=cand.start_bar + 1,
            phrase_aligned=cand.phrase_aligned,
            key=str(key),
            scale=str(scale),
            key_strength=round(float(key_strength), 3),
            loop_key=f"{loop_key} {loop_scale}",
            loop_key_strength=round(float(loop_strength), 3),
            tuning_hz=round(tuning_hz, 2),
            start_sec=round(s_samp / float(sr), 4),
            end_sec=round(e_samp / float(sr), 4),
            duration_sec=round(actual_dur, 4),
            sample_rate=sr,
            num_samples=int(loop_stereo.shape[0]),
            start_sample=s_samp,
            end_sample=e_samp,
            bit_depth=args.bit_depth,
            integrated_lufs=round(loop_lufs, 2),
            peak_dbfs=round(peak_dbfs, 2),
            seam_discontinuity_db=round(seam_disc_db, 2),
            scores={
                "total": round(cand.total_score, 4),
                "rhythm_repetition": round(cand.rhythm_repetition, 4),
                "harmonic_repetition": round(cand.harmonic_repetition, 4),
                "seam_continuity": round(cand.seam_continuity, 4),
                "phrase_alignment": round(cand.phrase_alignment, 4),
                "period_vs_grid_ms": round(
                    1000.0 * (cand.period_sec - (cand.end_sec - cand.start_sec)), 2
                ),
            },
        )
        extracted_metas.append(asdict(meta))

    return {
        "source_file": str(input_file),
        "status": "ok",
        "track_bpm": round(track_bpm, 2),
        "grid_source": grid.source,
        "beat_this_qc": grid.qc_status,
        "tuning_hz": round(tuning_hz, 2),
        "key": f"{track_key} {track_scale}",
        "loops": extracted_metas,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }


def discover_audio_files(input_path: Path, recursive: bool) -> List[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in AUDIO_EXTENSIONS else []
    iterator = input_path.rglob("*") if recursive else input_path.glob("*")
    return sorted(
        p for p in iterator if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def _worker_entry(payload: Tuple[Path, Path, Path, argparse.Namespace]) -> Dict[str, object]:
    return process_track(*payload)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract seamless 8-, 16-, or 32-beat stereo music loops using Essentia.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Input directory of audio files (or a single audio file).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("./extracted_loops"),
        help="Output directory for extracted WAV loops and manifest.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=3,
        help="Maximum number of diverse non-overlapping loops to extract per track.",
    )
    parser.add_argument(
        "--beats",
        type=int,
        nargs="+",
        default=[8, 16, 32],
        choices=[8, 16, 32],
        help="Allowed loop lengths in beats.",
    )
    parser.add_argument(
        "--xfade-ms",
        type=float,
        default=8.0,
        help="Pre-roll wrap-around micro-crossfade length in ms (0 to disable).",
    )
    parser.add_argument(
        "--bit-depth",
        type=int,
        default=24,
        choices=[16, 24, 32],
        help="Output WAV bit depth (16/24 PCM, 32 IEEE float).",
    )
    parser.add_argument(
        "--normalize",
        choices=["none", "peak", "lufs"],
        default="none",
        help="Loudness normalization mode.",
    )
    parser.add_argument(
        "--target-peak",
        type=float,
        default=-1.0,
        help="Target peak dBFS when --normalize peak is used.",
    )
    parser.add_argument(
        "--target-lufs",
        type=float,
        default=-14.0,
        help="Target integrated LUFS when --normalize lufs is used.",
    )
    parser.add_argument(
        "--min-bpm",
        type=int,
        default=60,
        help="Minimum BPM for rhythm estimation.",
    )
    parser.add_argument(
        "--max-bpm",
        type=int,
        default=190,
        help="Maximum BPM for rhythm estimation.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Scan input directory recursively.",
    )
    parser.add_argument(
        "--mirror-dirs",
        action="store_true",
        help="Mirror input subdirectory hierarchy under --output.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip tracks that already have --top-n loops in --output.",
    )
    parser.add_argument(
        "--audition-reps",
        type=int,
        default=0,
        help="If >=2, also write concatenated N-repetition preview WAVs in previews/.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(4, (os.cpu_count() or 2) // 2)),
        help="Number of parallel worker processes.",
    )
    parser.add_argument(
        "--beats-dir",
        type=Path,
        default=None,
        help="Directory of beat_this '<stem>.beats' files (time, beat-number) used as the "
        "bar grid. Defaults to <output>/beats. Missing files are generated with "
        "--beat-this-cmd if it exists; otherwise the Essentia grid is used.",
    )
    parser.add_argument(
        "--beat-this-cmd",
        type=Path,
        default=Path.home() / "code/beat_this/.venv/bin/beat_this",
        help="beat_this CLI used to create missing .beats files (CPU).",
    )
    parser.add_argument(
        "--retrack-beats",
        action="store_true",
        help="Re-run beat_this even if '<stem>.beats' already exists.",
    )
    parser.add_argument(
        "--no-beat-this",
        action="store_true",
        help="Ignore beat_this and use the Essentia beat grid only.",
    )
    parser.add_argument(
        "--min-repetition",
        type=float,
        default=0.15,
        help="Drop loops whose onset-envelope repetition (corr. with the audio one "
        "period later/earlier) is below this; such loops sound cut, not looped.",
    )
    parser.add_argument(
        "--key-profile",
        default="bgate",
        help="KeyExtractor profileType for per-loop key detection.",
    )
    parser.add_argument(
        "--min-key-strength",
        type=float,
        default=0.5,
        help="Loops below this key strength are tagged 'nokey' (drums/percussion).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path for JSON manifest (defaults to <output>/loops_manifest.json).",
    )
    return parser.parse_args(argv)


def run_beat_this_step(
    files: Sequence[Path], beats_dir: Path, cmd: Path, retrack: bool = False
) -> Dict[str, int]:
    """
    Step 2: make sure every input has a beat_this '<stem>.beats' (+ .qc.json).

      a) reuse existing files in `beats_dir`, or beat_this sidecars next to the
         audio ('<song>.beats' + '<song>.qc.json', copied into `beats_dir`)
         unless `retrack`
      b) run the beat_this CLI once on all missing files (CPU, model loaded once,
         strict-4/4 beatmap fix + QC gate enabled by default)
      c) files beat_this could not decode (e.g. FLAC with corrupt frames) are
         converted with ffmpeg to 22.05 kHz mono WAV in a temp dir and retried
      d) anything still missing falls back to the Essentia grid in step 3
    """
    import shutil
    import tempfile

    beats_dir.mkdir(parents=True, exist_ok=True)
    has = lambda f: (beats_dir / f"{f.stem}.beats").exists()
    stats = {
        "cached": 0, "sidecar": 0, "tracked": 0, "tracked_via_ffmpeg": 0,
        "essentia_fallback": 0,
    }

    if not retrack:
        for f in files:
            side = f.with_suffix(".beats")
            if not has(f) and side.exists():
                shutil.copy2(side, beats_dir / side.name)
                if side.with_suffix(".qc.json").exists():
                    shutil.copy2(side.with_suffix(".qc.json"), beats_dir / f"{f.stem}.qc.json")
                stats["sidecar"] += 1
    todo = list(files) if retrack else [f for f in files if not has(f)]
    stats["cached"] = len(files) - len(todo) - stats["sidecar"]
    if not todo:
        print(f"  beat_this: all {len(files)} beat maps cached in {beats_dir}")
        return stats
    if not cmd.exists():
        print(
            f"  beat_this: CLI not found at {cmd}; {len(todo)} file(s) will use the "
            "Essentia grid (install beat_this or pass --beat-this-cmd)"
        )
        stats["essentia_fallback"] = len(todo)
        return stats

    base = [str(cmd), "-o", str(beats_dir), "--gpu=-1"]
    print(f"  beat_this: tracking {len(todo)} file(s) on CPU -> {beats_dir}")
    subprocess.run(
        base[:1] + [str(f) for f in todo] + base[1:]
        + ["--qc-report", str(beats_dir / "beat_this_qc.tsv")],
        check=False,
    )
    failed = [f for f in todo if not has(f)]
    stats["tracked"] = len(todo) - len(failed)

    ffmpeg = shutil.which("ffmpeg")
    if failed and ffmpeg:
        print(f"  beat_this: {len(failed)} file(s) not decodable, retrying via ffmpeg WAV")
        with tempfile.TemporaryDirectory(prefix="beat_this_wav_") as tmp:
            wavs = []
            for f in failed:
                wav = Path(tmp) / f"{f.stem}.wav"
                r = subprocess.run(
                    [ffmpeg, "-v", "error", "-y", "-i", str(f), "-vn",
                     "-ac", "1", "-ar", "22050", str(wav)],
                    check=False,
                )
                if r.returncode == 0 and wav.exists():
                    wavs.append(wav)
            if wavs:
                subprocess.run(
                    base[:1] + [str(w) for w in wavs] + base[1:]
                    + ["--qc-report", str(beats_dir / "beat_this_qc_ffmpeg.tsv")],
                    check=False,
                )
        still = [f for f in failed if not has(f)]
        stats["tracked_via_ffmpeg"] = len(failed) - len(still)
        failed = still
    stats["essentia_fallback"] = len(failed)
    for f in failed:
        print(f"  beat_this: no beat map for {f.name} -> Essentia grid")
    return stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    input_path: Path = args.input.expanduser().resolve()
    output_dir: Path = args.output.expanduser().resolve()

    if not input_path.exists():
        sys.stderr.write(f"ERROR: Input path does not exist: {input_path}\n")
        return 1

    # Step 1: discover input audio
    files = discover_audio_files(input_path, recursive=args.recursive)
    if not files:
        sys.stderr.write(f"No supported audio files found in: {input_path}\n")
        return 1
    print(f"[essentia-loops] Step 1/4: found {len(files)} audio file(s) in {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    input_root = input_path if input_path.is_dir() else input_path.parent

    # Step 2: beat/downbeat tracking with beat_this (cached per track)
    beat_stats: Dict[str, int] = {}
    if args.no_beat_this:
        args.beats_dir = None
        print("[essentia-loops] Step 2/4: beat_this disabled -> Essentia grid for all tracks")
    else:
        if args.beats_dir is None:
            args.beats_dir = output_dir / "beats"
        args.beats_dir = Path(args.beats_dir).expanduser().resolve()
        print("[essentia-loops] Step 2/4: beat_this beat/downbeat tracking")
        beat_stats = run_beat_this_step(
            files, args.beats_dir, Path(args.beat_this_cmd).expanduser(), args.retrack_beats
        )
        print(f"  beat maps: {beat_stats}")

    # Step 3: Essentia analysis, loop selection and rendering (parallel per track)
    print(
        f"[essentia-loops] Step 3/4: extracting loops | "
        f"beats={args.beats} | top_n={args.top_n} | xfade={args.xfade_ms}ms | "
        f"wav={args.bit_depth}-bit | workers={args.workers}"
    )

    t0 = time.perf_counter()
    results: List[Dict[str, object]] = []
    tasks = [(f, input_root, output_dir, args) for f in files]

    if args.workers <= 1 or len(files) == 1:
        for i, task in enumerate(tasks, start=1):
            res = _worker_entry(task)
            results.append(res)
            _print_progress(i, len(files), res)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, res in enumerate(ex.map(_worker_entry, tasks), start=1):
                results.append(res)
                _print_progress(i, len(files), res)

    # Step 4: manifest
    total_loops = sum(len(r.get("loops", [])) for r in results)  # type: ignore
    manifest_path = (
        args.manifest.expanduser().resolve()
        if args.manifest
        else (output_dir / "loops_manifest.json")
    )
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "input": str(input_path),
        "output": str(output_dir),
        "config": {
            "top_n": args.top_n,
            "beats": args.beats,
            "xfade_ms": args.xfade_ms,
            "bit_depth": args.bit_depth,
            "normalize": args.normalize,
            "min_bpm": args.min_bpm,
            "max_bpm": args.max_bpm,
            "audition_reps": args.audition_reps,
            "beats_dir": str(args.beats_dir) if args.beats_dir else None,
            "key_profile": args.key_profile,
            "min_key_strength": args.min_key_strength,
            "min_repetition": args.min_repetition,
            "beat_maps": beat_stats,
        },
        "summary": {
            "tracks_processed": len(files),
            "tracks_ok": sum(1 for r in results if r.get("status") == "ok"),
            "tracks_skipped": sum(
                1 for r in results if str(r.get("status", "")).startswith("skipped")
            ),
            "tracks_failed": sum(
                1
                for r in results
                if r.get("status") not in ("ok", "skipped", "skipped_short")
            ),
            "total_loops_extracted": total_loops,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "tracks": results,
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"\n[essentia-loops] Step 4/4: done in {manifest['summary']['elapsed_sec']}s: "
        f"{total_loops} loop(s) extracted from {manifest['summary']['tracks_ok']}/{len(files)} tracks.\n"
        f"[essentia-loops] Manifest saved to: {manifest_path}"
    )
    return 0


def _print_progress(idx: int, total: int, res: Dict[str, object]) -> None:
    name = Path(str(res["source_file"])).name
    status = res.get("status")
    if status == "ok":
        loops = res.get("loops", [])
        summary = ", ".join(
            f"{l['num_beats']}b@bar{l['start_bar']}/{l['bpm']}bpm/{l['key']}{'m' if l['scale']=='minor' else ''}(score={l['scores']['total']:.2f},rep={l['scores']['rhythm_repetition']:.2f})"
            for l in loops  # type: ignore
        )
        print(
            f"  [{idx}/{total}] OK   {name} [{res.get('track_bpm')} BPM, grid={res.get('grid_source')}] "
            f"-> {len(loops)} loops: {summary} ({res.get('elapsed_sec')}s)"
        )
    else:
        print(
            f"  [{idx}/{total}] {str(status).upper():<5} {name} "
            f"({res.get('error', '')})"
        )


if __name__ == "__main__":
    sys.exit(main())
