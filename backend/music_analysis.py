from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import librosa
import numpy as np

from backend.instruments import NOTE_NAMES_SHARP, parse_chord_name


# Krumhansl-Schmuckler key profiles
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

# 36 Chord templates: 12 Major, 12 Minor, 12 Dominant 7th
def _build_chord_templates() -> tuple[list[str], np.ndarray]:
    names: list[str] = []
    vectors: list[np.ndarray] = []
    # Major
    for r in range(12):
        v = np.zeros(12, dtype=np.float64)
        v[r] = 1.0
        v[(r + 4) % 12] = 0.85
        v[(r + 7) % 12] = 0.90
        v /= np.linalg.norm(v)
        names.append(NOTE_NAMES_SHARP[r])
        vectors.append(v)
    # Minor
    for r in range(12):
        v = np.zeros(12, dtype=np.float64)
        v[r] = 1.0
        v[(r + 3) % 12] = 0.85
        v[(r + 7) % 12] = 0.90
        v /= np.linalg.norm(v)
        names.append(f"{NOTE_NAMES_SHARP[r]}m")
        vectors.append(v)
    # Dominant 7th (slight penalty weight 0.94 so clean triads win unless 7th is clear)
    for r in range(12):
        v = np.zeros(12, dtype=np.float64)
        v[r] = 1.0
        v[(r + 4) % 12] = 0.80
        v[(r + 7) % 12] = 0.82
        v[(r + 10) % 12] = 0.65
        v /= np.linalg.norm(v)
        v *= 0.94
        names.append(f"{NOTE_NAMES_SHARP[r]}7")
        vectors.append(v)
    return names, np.stack(vectors, axis=0)


CHORD_NAMES, CHORD_TEMPLATES = _build_chord_templates()


@dataclass
class RawChordSegment:
    measure: int
    beat: float
    time: float
    chord: str
    root: str
    quality: str


@dataclass
class MusicAnalysis:
    bpm: float
    beat_times: list[float]
    measure_starts: list[float]
    key: str
    key_confidence: float
    chords: list[RawChordSegment]
    duration: float
    y_harm: Optional[np.ndarray] = None


def _detect_key(chroma: np.ndarray) -> tuple[str, float]:
    """Krumhansl-Schmuckler key detection on 12-bin chroma."""
    if chroma.size == 0:
        return "C Major", 0.0
    mean_chroma = np.mean(chroma, axis=1).astype(np.float64)
    total = float(np.sum(mean_chroma))
    if total <= 1e-8:
        return "C Major", 0.0
    mean_chroma = mean_chroma / total

    best_key = "C Major"
    best_corr = -1.0
    second_corr = -1.0

    for root in range(12):
        maj_prof = np.roll(_MAJOR_PROFILE, root)
        min_prof = np.roll(_MINOR_PROFILE, root)
        c_maj = float(np.corrcoef(mean_chroma, maj_prof)[0, 1])
        c_min = float(np.corrcoef(mean_chroma, min_prof)[0, 1])
        for label, c in ((f"{NOTE_NAMES_SHARP[root]} Major", c_maj), (f"{NOTE_NAMES_SHARP[root]} Minor", c_min)):
            if np.isnan(c):
                continue
            if c > best_corr:
                second_corr = best_corr
                best_corr = c
                best_key = label
            elif c > second_corr:
                second_corr = c

    conf = float(np.clip((best_corr + 1.0) * 0.5, 0.0, 1.0))
    return best_key, round(conf, 3)


def _diatonic_chord_mask(key_str: str) -> np.ndarray:
    """Return small multiplicative prior boost for diatonic chords of detected key."""
    parts = key_str.split()
    root_name = parts[0] if parts else "C"
    mode = parts[1].lower() if len(parts) > 1 else "major"
    root_pc = NOTE_NAMES_SHARP.index(root_name) if root_name in NOTE_NAMES_SHARP else 0

    if mode == "minor":
        # Natural & harmonic minor common chords: i, III, iv, v, V, VI, VII
        diatonic = {
            (root_pc, "m"),
            ((root_pc + 3) % 12, ""),
            ((root_pc + 5) % 12, "m"),
            ((root_pc + 7) % 12, "m"),
            ((root_pc + 7) % 12, ""),
            ((root_pc + 7) % 12, "7"),
            ((root_pc + 8) % 12, ""),
            ((root_pc + 10) % 12, ""),
        }
    else:
        # Major key common chords: I, ii, iii, IV, V, V7, vi
        diatonic = {
            (root_pc, ""),
            ((root_pc + 2) % 12, "m"),
            ((root_pc + 4) % 12, "m"),
            ((root_pc + 5) % 12, ""),
            ((root_pc + 7) % 12, ""),
            ((root_pc + 7) % 12, "7"),
            ((root_pc + 9) % 12, "m"),
        }

    prior = np.ones(len(CHORD_NAMES), dtype=np.float64)
    for idx, cname in enumerate(CHORD_NAMES):
        pc, q = parse_chord_name(cname)
        if (pc, q) in diatonic:
            prior[idx] = 1.08
    return prior


def _viterbi_smooth_chords(obs_probs: np.ndarray, stay_prob: float = 0.58) -> list[int]:
    """Smooth sequence of frame chord likelihoods via Viterbi HMM."""
    T, N = obs_probs.shape
    if T == 0:
        return []
    eps = 1e-9
    log_obs = np.log(np.clip(obs_probs, eps, None))
    log_stay = np.log(stay_prob)
    log_switch = np.log((1.0 - stay_prob) / max(1, N - 1))

    dp = np.zeros((T, N), dtype=np.float64)
    back = np.zeros((T, N), dtype=np.int32)
    dp[0] = log_obs[0]

    for t in range(1, T):
        prev = dp[t - 1]
        best_prev_idx = int(np.argmax(prev))
        best_prev_val = prev[best_prev_idx]
        for j in range(N):
            stay_val = prev[j] + log_stay
            switch_val = best_prev_val + log_switch
            if stay_val >= switch_val:
                dp[t, j] = stay_val + log_obs[t, j]
                back[t, j] = j
            else:
                dp[t, j] = switch_val + log_obs[t, j]
                back[t, j] = best_prev_idx

    path = [0] * T
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(T - 2, -1, -1):
        path[t] = int(back[t + 1, path[t + 1]])
    return path


def _build_regular_beat_grid(
    detected_beats: np.ndarray,
    tempo: float,
    duration: float,
) -> list[float]:
    beat_period = 60.0 / max(40.0, tempo)
    if detected_beats.size < 2:
        t = 0.0
        grid = []
        while t < duration + 0.01:
            grid.append(round(t, 4))
            t += beat_period
        return grid

    beats = list(float(b) for b in detected_beats if 0.0 <= b <= duration + 0.05)
    if not beats:
        return [round(i * beat_period, 4) for i in range(max(4, int(np.ceil(duration / beat_period))))]

    # Prepend beats back to ~0.0 so bar 1 aligns cleanly with audio start
    first = beats[0]
    while first - beat_period >= -0.05:
        first -= beat_period
        if first >= -0.02:
            beats.insert(0, max(0.0, first))
    # If beat 0 is near 0 (e.g. 0.05s), snap close to 0 or keep 0.0 anchor if gap > 0.4*period
    if beats[0] > 0.35 * beat_period:
        beats.insert(0, 0.0)

    # Extend to duration
    last = beats[-1]
    while last + beat_period <= duration + 0.2:
        last += beat_period
        beats.append(last)

    return [round(b, 4) for b in beats]


def analyze_music(y: np.ndarray, sr: int = 22050) -> MusicAnalysis:
    """
    Analyze harmonic/percussive structure, tempo, beat grid, musical key,
    and beat-synchronous smoothed chords.
    """
    duration = float(len(y)) / float(sr)
    if y.size == 0 or float(np.max(np.abs(y))) < 1e-6:
        bpm = 120.0
        beat_period = 60.0 / bpm
        beats = [round(i * beat_period, 4) for i in range(max(4, int(np.ceil(duration / beat_period))))]
        measure_starts = beats[::4]
        return MusicAnalysis(
            bpm=bpm,
            beat_times=beats,
            measure_starts=measure_starts,
            key="C Major",
            key_confidence=0.0,
            chords=[],
            duration=duration,
            y_harm=y,
        )

    y_harm, y_perc = librosa.effects.hpss(y)

    # 1. Tempo & Beats
    onset_signal = y_perc + 0.45 * y_harm
    try:
        tempo_raw, beat_frames = librosa.beat.beat_track(y=onset_signal, sr=sr, hop_length=512)
        tempo = float(np.atleast_1d(tempo_raw)[0])
        beat_times_arr = librosa.frames_to_time(beat_frames, sr=sr, hop_length=512)
    except Exception:
        tempo = 120.0
        beat_times_arr = np.array([], dtype=np.float64)

    if not np.isfinite(tempo) or tempo <= 0.0:
        tempo = 120.0
    while tempo < 65.0:
        tempo *= 2.0
    while tempo > 185.0:
        tempo /= 2.0
    tempo = round(tempo, 1)

    beat_times = _build_regular_beat_grid(beat_times_arr, tempo, duration)
    if len(beat_times) < 4:
        bp = 60.0 / tempo
        beat_times = [round(i * bp, 4) for i in range(4)]

    measure_starts = beat_times[::4]

    # 2. CQT Chroma on harmonic component
    try:
        chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=512)
    except Exception:
        chroma = librosa.feature.chroma_stft(y=y_harm, sr=sr, hop_length=512)

    key_str, key_conf = _detect_key(chroma)
    diatonic_prior = _diatonic_chord_mask(key_str)

    # 3. Beat-synchronous chords (evaluate per 2-beat window: beats 1 and 3 of each measure)
    frame_times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=512)
    slot_windows: list[tuple[int, float, float, float]] = []  # (measure_idx, beat_num, t_start, t_end)
    for m_idx in range(len(measure_starts)):
        b0 = m_idx * 4
        t_m_start = beat_times[b0]
        t_b3 = beat_times[b0 + 2] if (b0 + 2) < len(beat_times) else (t_m_start + 2.0 * 60.0 / tempo)
        t_m_end = beat_times[b0 + 4] if (b0 + 4) < len(beat_times) else min(duration, t_m_start + 4.0 * 60.0 / tempo)
        if t_m_start >= duration - 0.05:
            break
        slot_windows.append((m_idx, 1.0, t_m_start, min(t_b3, duration)))
        if t_b3 < duration - 0.15:
            slot_windows.append((m_idx, 3.0, t_b3, min(t_m_end, duration)))

    chords: list[RawChordSegment] = []
    if slot_windows and chroma.shape[1] > 0:
        slot_scores = []
        valid_slots = []
        for slot in slot_windows:
            _, _, ts, te = slot
            mask = (frame_times >= ts) & (frame_times <= max(te, ts + 0.05))
            if not np.any(mask):
                idx = int(np.argmin(np.abs(frame_times - ts)))
                vec = chroma[:, idx].astype(np.float64)
            else:
                vec = np.mean(chroma[:, mask], axis=1).astype(np.float64)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                vec = vec / norm
            else:
                vec = np.ones(12, dtype=np.float64) / np.sqrt(12.0)
            sim = np.clip(CHORD_TEMPLATES @ vec, 0.01, None) * diatonic_prior
            # Sharpen slightly to prefer crisp matches
            probs = np.exp(14.0 * sim)
            probs /= np.sum(probs)
            slot_scores.append(probs)
            valid_slots.append(slot)

        if slot_scores:
            path = _viterbi_smooth_chords(np.stack(slot_scores, axis=0), stay_prob=0.55)
            prev_cname = None
            for slot, c_idx in zip(valid_slots, path):
                m_idx, beat_num, ts, _ = slot
                cname = CHORD_NAMES[c_idx]
                if cname != prev_cname:
                    pc, qual = parse_chord_name(cname)
                    chords.append(
                        RawChordSegment(
                            measure=m_idx,
                            beat=beat_num,
                            time=round(ts, 4),
                            chord=cname,
                            root=NOTE_NAMES_SHARP[pc],
                            quality=qual,
                        )
                    )
                    prev_cname = cname

    return MusicAnalysis(
        bpm=tempo,
        beat_times=beat_times,
        measure_starts=measure_starts,
        key=key_str,
        key_confidence=key_conf,
        chords=chords,
        duration=duration,
        y_harm=y_harm,
    )
