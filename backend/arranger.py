from __future__ import annotations

from itertools import product
from typing import Optional

import numpy as np

from backend.instruments import (
    INSTRUMENTS,
    ChordDiagram,
    get_chord_diagram,
    key_to_tonic_pc,
    map_midi_to_kalimba,
    midi_to_jianpu,
    midi_to_note_name,
    parse_chord_name,
    transpose_chord_name,
)
from backend.models import (
    ArrangementResult,
    ChordEvent,
    DifficultyInfo,
    FingeringAlternative,
    NoteEvent,
    TabMeasure,
    TabNote,
)
from backend.music_analysis import MusicAnalysis


GUITAR_EASY_CHORDS = {
    "C", "G", "D", "A", "E", "Am", "Em", "Dm",
    "C7", "G7", "D7", "A7", "E7", "Am7", "Em7", "Dm7", "Cmaj7", "Fmaj7",
}
UKULELE_EASY_CHORDS = {
    "C", "G", "F", "Am", "Dm", "Em", "A", "D",
    "C7", "G7", "F7", "A7", "Am7", "Cmaj7", "Em7",
}

DEFAULT_STRUM_PATTERN_8 = ["↓", "—", "↓", "↑", "—", "↑", "↓", "↑"]
DEFAULT_STRUM_PATTERN_16 = [
    "↓", "—", "—", "—", "↓", "—", "↑", "—",
    "—", "—", "↑", "—", "↓", "—", "↑", "—",
]


def _fold_midi_into_range(midi: int, low: int, high: int) -> int:
    m = int(midi)
    if low > high:
        return m
    while m < low:
        m += 12
    while m > high:
        m -= 12
    # If octave shift overshot due to narrow span (< 12 semitones), pick closest octave
    if m < low or m > high:
        candidates = []
        for k in range(-4, 5):
            cand = int(midi) + 12 * k
            dist = 0 if low <= cand <= high else min(abs(cand - low), abs(cand - high))
            candidates.append((dist, abs(cand - (low + high) * 0.5), cand))
        candidates.sort()
        m = candidates[0][2]
    return m


def _time_to_beat_float(t: float, beat_times: list[float], bpm: float) -> float:
    if not beat_times:
        return max(0.0, t * (bpm / 60.0))
    arr = np.asarray(beat_times, dtype=np.float64)
    if t <= arr[0]:
        bp = (arr[1] - arr[0]) if len(arr) > 1 else (60.0 / bpm)
        return max(0.0, (t - arr[0]) / max(0.1, bp))
    if t >= arr[-1]:
        bp = (arr[-1] - arr[-2]) if len(arr) > 1 else (60.0 / bpm)
        return (len(arr) - 1) + (t - arr[-1]) / max(0.1, bp)
    idx = int(np.searchsorted(arr, t, side="right")) - 1
    idx = max(0, min(idx, len(arr) - 2))
    span = max(1e-4, arr[idx + 1] - arr[idx])
    return idx + (t - arr[idx]) / span


def _step_to_time(step: int, steps_per_beat: int, beat_times: list[float], bpm: float) -> float:
    beat_f = float(step) / float(steps_per_beat)
    if not beat_times:
        return round(beat_f * (60.0 / bpm), 4)
    idx = int(np.floor(beat_f))
    frac = beat_f - idx
    if idx < 0:
        return 0.0
    if idx >= len(beat_times) - 1:
        bp = (beat_times[-1] - beat_times[-2]) if len(beat_times) > 1 else (60.0 / bpm)
        return round(beat_times[-1] + (beat_f - (len(beat_times) - 1)) * bp, 4)
    return round(beat_times[idx] + frac * (beat_times[idx + 1] - beat_times[idx]), 4)


def recommend_capo(
    instrument: str,
    chords: list[str],
    notes: list[NoteEvent],
    open_midis: list[int],
    max_fret: int,
) -> tuple[int, str]:
    """Evaluate Capo 0..7 for Guitar/Ukulele to maximize open chords and low-fret comfort."""
    spec = INSTRUMENTS.get(instrument)
    if not spec or not spec.supports_capo or not open_midis:
        return 0, "当前乐器通常不使用变调夹。"

    easy_set = GUITAR_EASY_CHORDS if instrument == "guitar" else UKULELE_EASY_CHORDS
    base_low = min(open_midis)
    base_high = max(open_midis) + max_fret

    best_capo = 0
    best_score = -1e9
    best_ratio = 0.0

    # Baseline score at capo=0
    c0_ratio = 0.0
    for capo in range(0, 8):
        if chords:
            easy_hits = 0
            for ch in chords:
                transposed = transpose_chord_name(ch, -capo)
                if transposed in easy_set:
                    easy_hits += 1
            chord_ratio = easy_hits / len(chords)
        else:
            chord_ratio = 0.5

        if notes:
            playable = 0
            open_hits = 0
            eff_opens = [m + capo for m in open_midis]
            for n in notes[:120]:
                m = _fold_midi_into_range(n.midi, min(eff_opens), max(eff_opens) + max_fret)
                frets = [m - om for om in eff_opens if 0 <= m - om <= 5]
                if frets:
                    playable += 1
                if 0 in frets:
                    open_hits += 1
            note_comfort = playable / min(len(notes), 120)
            open_bonus = open_hits / min(len(notes), 120)
        else:
            note_comfort = 0.5
            open_bonus = 0.2

        # Small penalty for higher capo so Capo 0 wins ties naturally
        score = 2.4 * chord_ratio + 1.0 * note_comfort + 0.55 * open_bonus - 0.045 * capo
        if capo == 0:
            c0_ratio = chord_ratio
            score += 0.12  # bias to keep Capo 0 if already great
        if score > best_score:
            best_score = score
            best_capo = capo
            best_ratio = chord_ratio

    pct = int(round(best_ratio * 100))
    if best_capo == 0:
        if chords:
            return 0, f"原调开放和弦占比 {pct}%，无需变调夹即可舒适演奏。"
        return 0, "当前把位已十分顺手，无需使用变调夹。"
    if chords and best_ratio > c0_ratio + 0.15:
        return best_capo, f"推荐第 {best_capo} 品：可将曲目转换为 {pct}% 开放和弦指型，大幅减少横按难度。"
    return best_capo, f"推荐第 {best_capo} 品：可使主旋律与和弦落入低把位空弦区，按弦更省力。"


def _quantize_notes_to_grid(
    raw_notes: list[NoteEvent],
    analysis: MusicAnalysis,
    steps_per_beat: int,
    transpose: int,
    sensitivity: float,
) -> dict[int, list[NoteEvent]]:
    """Quantize NoteEvents onto integer rhythmic steps and merge duplicates."""
    # Sensitivity also acts as a soft confidence gate when re-arranging without re-running ML
    conf_floor = float(np.clip(0.50 - 0.42 * sensitivity, 0.08, 0.52))
    grid: dict[int, dict[int, NoteEvent]] = {}

    for n in raw_notes:
        if n.confidence < conf_floor and n.voice != "melody":
            continue
        b_start = _time_to_beat_float(n.start_time, analysis.beat_times, analysis.bpm)
        b_end = _time_to_beat_float(n.end_time, analysis.beat_times, analysis.bpm)
        step = max(0, int(round(b_start * steps_per_beat)))
        dur_beats = max(0.25, b_end - b_start)
        shifted_midi = int(np.clip(n.midi + transpose, 21, 108))

        bucket = grid.setdefault(step, {})
        existing = bucket.get(shifted_midi)
        if existing is None or n.confidence > existing.confidence:
            bucket[shifted_midi] = NoteEvent(
                start_time=n.start_time,
                end_time=max(n.end_time, n.start_time + dur_beats * (60.0 / analysis.bpm)),
                midi=shifted_midi,
                confidence=n.confidence,
                voice=n.voice,
            )

    return {step: sorted(m_map.values(), key=lambda x: -x.midi) for step, m_map in sorted(grid.items())}


def _select_voices_for_slice(
    slice_notes: list[NoteEvent],
    instrument: str,
    mode: str,
    max_polyphony: int,
    prev_melody_midi: Optional[int],
    play_low: int,
    play_high: int,
) -> tuple[list[tuple[NoteEvent, int, str]], Optional[int]]:
    """
    Choose notes and voice roles for one rhythmic step.
    Returns list of (original_NoteEvent, folded_midi, voice_role) and updated prev_melody_midi.
    """
    if not slice_notes:
        return [], prev_melody_midi

    if instrument == "bass":
        # Pick lowest strong note and fold into bass register
        bass_candidates = sorted(slice_notes, key=lambda n: (n.midi, -n.confidence))
        chosen = bass_candidates[0]
        folded = _fold_midi_into_range(chosen.midi, play_low, play_high)
        return [(chosen, folded, "bass")], prev_melody_midi

    if mode == "melody":
        # Skyline with continuity smoothing
        mel_tagged = [n for n in slice_notes if n.voice == "melody"]
        pool = mel_tagged if mel_tagged else slice_notes
        if prev_melody_midi is not None and len(pool) > 1:
            best = max(
                pool,
                key=lambda n: (
                    n.confidence
                    + 0.015 * (n.midi - 48)
                    - 0.03 * max(0, abs(_fold_midi_into_range(n.midi, play_low, play_high) - prev_melody_midi) - 10)
                ),
            )
        else:
            best = max(pool, key=lambda n: (n.midi * 0.02 + n.confidence))
        folded = _fold_midi_into_range(best.midi, play_low, play_high)
        return [(best, folded, "melody")], folded

    # Fingerstyle (polyphonic)
    cap = max(1, min(max_polyphony, 4 if instrument == "guitar" else 3 if instrument == "ukulele" else 2))
    sorted_by_pitch = sorted(slice_notes, key=lambda n: (-n.midi, -n.confidence))

    selected: list[tuple[NoteEvent, int, str]] = []
    used_midis: set[int] = set()

    # 1. Top melody voice
    top = sorted_by_pitch[0]
    top_folded = _fold_midi_into_range(top.midi, play_low, play_high)
    selected.append((top, top_folded, "melody"))
    used_midis.add(top_folded)

    # 2. Lowest bass voice (if cap >= 2 and distinct)
    if cap >= 2 and len(sorted_by_pitch) >= 2:
        low_cand = sorted_by_pitch[-1]
        low_folded = _fold_midi_into_range(low_cand.midi, play_low, play_high)
        if low_folded not in used_midis and abs(top_folded - low_folded) >= 3:
            selected.append((low_cand, low_folded, "bass"))
            used_midis.add(low_folded)

    # 3. Inner harmony notes ordered by confidence
    if len(selected) < cap and len(sorted_by_pitch) > 2:
        middle = sorted(sorted_by_pitch[1:-1], key=lambda n: -n.confidence)
        for harm in middle:
            if len(selected) >= cap:
                break
            hf = _fold_midi_into_range(harm.midi, play_low, play_high)
            if hf not in used_midis:
                selected.append((harm, hf, "harmony"))
                used_midis.add(hf)

    return selected, top_folded


def _build_strum_slices(
    total_steps: int,
    steps_per_measure: int,
    steps_per_beat: int,
    chord_by_step: list[str],
    instrument: str,
    effective_open: list[int],
    capo: int,
    max_fret: int,
    analysis: MusicAnalysis,
) -> list[dict]:
    """Generate clean chord-strumming TAB slices for 'chords' accompaniment mode."""
    pattern = DEFAULT_STRUM_PATTERN_8 if steps_per_beat == 2 else DEFAULT_STRUM_PATTERN_16
    num_strings = len(effective_open)
    slices: list[dict] = []

    for step in range(total_steps):
        pat_idx = step % len(pattern)
        sym = pattern[pat_idx]
        if sym == "—":
            continue
        sounding_chord = chord_by_step[step] if step < len(chord_by_step) else "C"
        shape_name = transpose_chord_name(sounding_chord, -capo)
        diag = get_chord_diagram(instrument, shape_name, sounding_chord)
        if diag is None:
            continue

        # diag.frets is ordered low-to-high string (diagram left-to-right).
        # TAB string index 0..num_strings-1 is high-to-low (top-to-bottom).
        # Wait: for Ukulele High-G, diagram order is [G, C, E, A] and TAB order is [A, E, C, G],
        # which is ALSO the exact reverse! Let's verify:
        # Guitar diagram: [E2, A2, D3, G3, B3, e4] -> reversed -> [e4, B3, G3, D3, A2, E2] = Guitar TAB!
        # Ukulele diagram: [G4, C4, E4, A4] -> reversed -> [A4, E4, C4, G4] = Ukulele TAB!
        tab_frets = list(reversed(diag.frets))
        if sym == "↓":
            # Downstrum hits bass + upper strings (or all active strings)
            indices = [s for s in range(num_strings) if 0 <= tab_frets[s] <= max_fret]
        else:
            # Upstrum brushes top 3 strings
            indices = [s for s in range(min(3, num_strings)) if 0 <= tab_frets[s] <= max_fret]
            if not indices:
                indices = [s for s in range(num_strings) if 0 <= tab_frets[s] <= max_fret]

        t_start = _step_to_time(step, steps_per_beat, analysis.beat_times, analysis.bpm)
        dur_steps = 1 if steps_per_beat == 2 else 2
        dur_sec = max(0.12, dur_steps * (60.0 / analysis.bpm) / steps_per_beat)
        notes_data = []
        for s_idx in indices:
            fret = tab_frets[s_idx]
            midi = effective_open[s_idx] + fret
            notes_data.append(
                {
                    "midi": midi,
                    "string": s_idx,
                    "fret": fret,
                    "voice": "strum",
                    "confidence": 0.9,
                    "duration_steps": dur_steps,
                    "start_time": t_start,
                    "duration_sec": round(dur_sec, 4),
                    "alternatives": [{"string": s_idx, "fret": fret}],
                }
            )
        if notes_data:
            slices.append({"step": step, "notes": notes_data})

    return slices


def _optimize_fretboard_viterbi(
    slices: list[tuple[int, list[tuple[NoteEvent, int, str]], int]],
    effective_open: list[int],
    max_fret: int,
    comfortable_span: int = 4,
) -> tuple[list[dict], float]:
    """
    Globally optimize (string, fret) assignments across all rhythmic slices via Viterbi DP.

    Returns:
        (resolved_slices, avg_shift)
    """
    num_strings = len(effective_open)
    if not slices or num_strings == 0:
        return [], 0.0

    def note_candidates(midi: int) -> list[tuple[int, int]]:
        cands = []
        for s_idx, open_m in enumerate(effective_open):
            f = midi - open_m
            if 0 <= f <= max_fret:
                cands.append((s_idx, f))
        return sorted(cands, key=lambda x: (x[1], x[0]))

    def build_slice_states(note_items: list[tuple[NoteEvent, int, str]]) -> tuple[list[tuple[tuple[int, int], ...]], list[tuple[NoteEvent, int, str]]]:
        items = list(note_items)
        # Ensure each item has at least one playable string via octave adjustment
        fixed_items: list[tuple[NoteEvent, int, str]] = []
        low_m, high_m = min(effective_open), max(effective_open) + max_fret
        for ne, m, voice in items:
            cands = note_candidates(m)
            if not cands:
                m = _fold_midi_into_range(m, low_m, high_m)
                cands = note_candidates(m)
            if cands:
                fixed_items.append((ne, m, voice))
        if not fixed_items:
            return [], []

        for span_limit in (comfortable_span, comfortable_span + 2, max_fret):
            work = list(fixed_items)
            while work:
                per_note_cands = [note_candidates(m) for _, m, _ in work]
                valid_states: list[tuple[tuple[int, int], ...]] = []
                for combo in product(*per_note_cands):
                    strings = [s for s, _ in combo]
                    if len(set(strings)) != len(strings):
                        continue
                    nonzero = [f for _, f in combo if f > 0]
                    span = (max(nonzero) - min(nonzero)) if len(nonzero) >= 2 else 0
                    if span <= span_limit:
                        valid_states.append(combo)
                if valid_states:
                    return valid_states, work
                # Drop lowest-priority inner/harmony note if too dense for strings
                if len(work) > 1:
                    # Prefer dropping harmony over bass over melody
                    drop_idx = next(
                        (idx for idx, (_, _, v) in enumerate(work) if v == "harmony"),
                        len(work) - 1,
                    )
                    work.pop(drop_idx)
                else:
                    break
        return [], []

    def emission_cost(state: tuple[tuple[int, int], ...], items: list[tuple[NoteEvent, int, str]]) -> float:
        nonzero = [f for _, f in state if f > 0]
        open_cnt = sum(1 for _, f in state if f == 0)
        mean_f = (sum(nonzero) / len(nonzero)) if nonzero else 0.0
        span = (max(nonzero) - min(nonzero)) if len(nonzero) >= 2 else 0
        high_pen = sum(max(0, f - 10) * 0.75 for _, f in state)
        voice_pen = 0.0
        for (s_idx, _), (_, _, voice) in zip(state, items):
            if voice == "bass" and s_idx < num_strings // 2:
                voice_pen += 0.55
            elif voice == "melody" and s_idx > num_strings - 2 and num_strings >= 4:
                voice_pen += 0.35
        return 0.22 * mean_f - 0.50 * open_cnt + 0.65 * span + high_pen + voice_pen

    def hand_position(state: tuple[tuple[int, int], ...], fallback: float) -> float:
        nonzero = [f for _, f in state if f > 0]
        return (sum(nonzero) / len(nonzero)) if nonzero else fallback

    # Prepare DP states per slice
    prepared: list[tuple[int, list[tuple[NoteEvent, int, str]], list[tuple[tuple[int, int], ...]]]] = []
    for step, items, dur_steps in slices:
        states, kept_items = build_slice_states(items)
        if states and kept_items:
            prepared.append((step, kept_items, states, dur_steps))

    if not prepared:
        return [], 0.0

    dp_costs: list[list[float]] = []
    dp_back: list[list[int]] = []
    dp_pos: list[list[float]] = []

    first_step, first_items, first_states, _ = prepared[0]
    c0 = [emission_cost(st, first_items) for st in first_states]
    p0 = [hand_position(st, 1.0) for st in first_states]
    dp_costs.append(c0)
    dp_back.append([-1] * len(first_states))
    dp_pos.append(p0)

    for idx in range(1, len(prepared)):
        _, items, states, _ = prepared[idx]
        prev_costs = dp_costs[idx - 1]
        prev_pos = dp_pos[idx - 1]
        prev_states = prepared[idx - 1][2]
        cur_costs = []
        cur_back = []
        cur_pos = []
        for st in states:
            emit = emission_cost(st, items)
            best_val = 1e18
            best_prev = 0
            best_p = 1.0
            for pj, pcost in enumerate(prev_costs):
                hp = hand_position(st, prev_pos[pj])
                shift = abs(hp - prev_pos[pj])
                # Tiny reward for keeping hand steady
                total = pcost + emit + 0.72 * shift
                if total < best_val:
                    best_val = total
                    best_prev = pj
                    best_p = hp
            cur_costs.append(best_val)
            cur_back.append(best_prev)
            cur_pos.append(best_p)
        dp_costs.append(cur_costs)
        dp_back.append(cur_back)
        dp_pos.append(cur_pos)

    # Backtrack
    chosen_indices = [0] * len(prepared)
    chosen_indices[-1] = int(np.argmin(dp_costs[-1]))
    for idx in range(len(prepared) - 2, -1, -1):
        chosen_indices[idx] = dp_back[idx + 1][chosen_indices[idx + 1]]

    shifts = []
    prev_hp: Optional[float] = None
    resolved: list[dict] = []
    for idx, (step, kept_items, states, dur_steps) in enumerate(prepared):
        st = states[chosen_indices[idx]]
        hp = hand_position(st, prev_hp if prev_hp is not None else 1.0)
        if prev_hp is not None:
            shifts.append(abs(hp - prev_hp))
        prev_hp = hp

        notes_data = []
        for (s_idx, fret), (ne, midi, voice) in zip(st, kept_items):
            alts = [
                {"string": cs, "fret": cf}
                for cs, cf in note_candidates(midi)
            ]
            notes_data.append(
                {
                    "ne": ne,
                    "midi": midi,
                    "string": s_idx,
                    "fret": fret,
                    "voice": voice,
                    "confidence": ne.confidence,
                    "duration_steps": dur_steps,
                    "alternatives": alts,
                }
            )
        resolved.append({"step": step, "notes": notes_data})

    avg_shift = float(np.mean(shifts)) if shifts else 0.0
    return resolved, round(avg_shift, 2)


def _compute_difficulty(
    tab_notes: list[TabNote],
    avg_shift: float,
    is_fretted: bool,
    mode: str,
) -> DifficultyInfo:
    if not tab_notes:
        return DifficultyInfo(level=1, label="入门友好", max_fret=0, open_string_ratio=1.0, avg_shift=0.0)

    if not is_fretted:
        # Kalimba / Jianpu difficulty based on note density & accidentals
        acc_ratio = sum(1 for n in tab_notes if "#" in n.jianpu) / len(tab_notes)
        level = 1 if acc_ratio < 0.05 else 2 if acc_ratio < 0.15 else 3
        labels = {1: "入门友好", 2: "轻松上手", 3: "进阶排谱"}
        return DifficultyInfo(level=level, label=labels[level], max_fret=0, open_string_ratio=1.0, avg_shift=0.0)

    frets = [n.fret for n in tab_notes if n.fret >= 0]
    max_fret = max(frets) if frets else 0
    open_ratio = round(sum(1 for f in frets if f == 0) / max(1, len(frets)), 3)
    high_ratio = sum(1 for f in frets if f >= 8) / max(1, len(frets))

    score = 1.0
    if max_fret > 5:
        score += 0.8
    if max_fret > 9:
        score += 0.9
    if avg_shift > 1.5:
        score += 0.7
    if avg_shift > 3.0:
        score += 0.8
    if open_ratio < 0.25:
        score += 0.6
    if high_ratio > 0.25:
        score += 0.6
    if mode == "melody":
        score -= 0.4

    level = int(np.clip(round(score), 1, 5))
    labels = {
        1: "入门友好",
        2: "轻松上手",
        3: "进阶指弹",
        4: "中高难度",
        5: "演奏级",
    }
    return DifficultyInfo(
        level=level,
        label=labels[level],
        max_fret=max_fret,
        open_string_ratio=open_ratio,
        avg_shift=avg_shift,
    )


def build_arrangement(
    raw_notes: list[NoteEvent],
    analysis: MusicAnalysis,
    instrument: str = "guitar",
    tuning: str = "standard",
    mode: str = "fingerstyle",
    capo: int = 0,
    transpose: int = 0,
    quantize: str = "1/8",
    sensitivity: float = 0.5,
    max_polyphony: int = 4,
) -> ArrangementResult:
    """
    Transform raw transcribed NoteEvents + MusicAnalysis into a playable,
    ergonomically optimized ArrangementResult for the chosen instrument.
    """
    from backend.exporters import format_ascii_tab  # local import avoids circular dependency

    spec = INSTRUMENTS.get(instrument, INSTRUMENTS["guitar"])
    instrument = spec.id
    if tuning not in spec.tunings:
        tuning = spec.default_tuning
    tuning_spec = spec.tunings[tuning]

    if not spec.supports_capo:
        capo = 0

    steps_per_beat = 2 if quantize == "1/8" else 4
    steps_per_measure = 4 * steps_per_beat

    # Apply transpose to chords & key
    transposed_key = analysis.key
    if transpose != 0 and analysis.key:
        parts = analysis.key.split()
        root_s = parts[0]
        qual_s = " ".join(parts[1:]) if len(parts) > 1 else "Major"
        transposed_root = transpose_chord_name(root_s, transpose)
        transposed_key = f"{transposed_root} {qual_s}"

    tonic_pc = 0 if (instrument == "jianpu" and tuning == "fixed_c") else key_to_tonic_pc(transposed_key)

    # Quantize raw notes
    quantized_grid = _quantize_notes_to_grid(
        raw_notes=raw_notes,
        analysis=analysis,
        steps_per_beat=steps_per_beat,
        transpose=transpose,
        sensitivity=sensitivity,
    )

    max_note_step = max(quantized_grid.keys(), default=0)
    beat_total_measures = max(1, len(analysis.measure_starts))
    # Limit trailing silent measures cleanly while covering all detected notes
    total_measures = max(1, max(beat_total_measures, (max_note_step // steps_per_measure) + 1))
    # Cap empty trailing bars if beat grid slightly overshot duration
    if max_note_step > 0:
        total_measures = min(total_measures, max((max_note_step // steps_per_measure) + 2, beat_total_measures))
    total_steps = total_measures * steps_per_measure

    # Build chord map across steps
    chord_events_all: list[ChordEvent] = []
    chord_by_step = ["C"] * total_steps
    if analysis.chords:
        sorted_chords = sorted(analysis.chords, key=lambda c: (c.measure, c.beat))
        for idx, ch in enumerate(sorted_chords):
            sounding = transpose_chord_name(ch.chord, transpose)
            display = transpose_chord_name(sounding, -capo) if capo > 0 else sounding
            pc, qual = parse_chord_name(sounding)
            ce = ChordEvent(
                measure=ch.measure,
                beat=ch.beat,
                time=ch.time,
                chord=sounding,
                display_chord=display,
                root=sounding[: len(sounding) - len(qual)],
                quality=qual,
            )
            if ch.measure < total_measures:
                chord_events_all.append(ce)
            c_step = max(0, int(round((ch.measure * 4 + (ch.beat - 1.0)) * steps_per_beat)))
            next_step = total_steps
            if idx + 1 < len(sorted_chords):
                nc = sorted_chords[idx + 1]
                next_step = min(total_steps, max(c_step, int(round((nc.measure * 4 + (nc.beat - 1.0)) * steps_per_beat))))
            if idx == 0 and c_step > 0:
                for s in range(0, min(c_step, total_steps)):
                    chord_by_step[s] = sounding
            for s in range(c_step, next_step):
                chord_by_step[s] = sounding
    else:
        # Derive simple fallback chord from key root
        root_pc = key_to_tonic_pc(transposed_key)
        is_minor = "minor" in transposed_key.lower()
        from backend.instruments import NOTE_NAMES_SHARP
        fallback = f"{NOTE_NAMES_SHARP[root_pc]}{'m' if is_minor else ''}"
        chord_by_step = [fallback] * total_steps

    # Smart Capo Recommendation
    sounding_chord_list = [ce.chord for ce in chord_events_all] or ([chord_by_step[0]] if chord_by_step else [])
    rec_capo, capo_reason = recommend_capo(
        instrument=instrument,
        chords=sounding_chord_list,
        notes=raw_notes,
        open_midis=tuning_spec.open_midis,
        max_fret=spec.max_fret,
    )

    # Effective open MIDIs with Capo
    effective_open = [m + capo for m in tuning_spec.open_midis]
    if spec.is_fretted and effective_open:
        play_low = min(effective_open)
        play_high = max(effective_open) + spec.max_fret
    elif instrument == "kalimba":
        play_low, play_high = 60, 88
    else:
        play_low, play_high = 36, 96

    # Build TabNotes per measure
    all_tab_notes: list[TabNote] = []
    avg_shift = 0.0
    note_counter = 0

    if spec.is_fretted and mode == "chords" and instrument in ("guitar", "ukulele"):
        resolved_slices = _build_strum_slices(
            total_steps=total_steps,
            steps_per_measure=steps_per_measure,
            steps_per_beat=steps_per_beat,
            chord_by_step=chord_by_step,
            instrument=instrument,
            effective_open=effective_open,
            capo=capo,
            max_fret=spec.max_fret,
            analysis=analysis,
        )
        for sl in resolved_slices:
            step = sl["step"]
            for nd in sl["notes"]:
                m = nd["midi"]
                all_tab_notes.append(
                    TabNote(
                        id=f"n_{note_counter}",
                        step=step,
                        duration_steps=nd["duration_steps"],
                        start_time=nd["start_time"],
                        duration_sec=nd["duration_sec"],
                        midi=m,
                        note_name=midi_to_note_name(m),
                        string=nd["string"],
                        fret=nd["fret"],
                        jianpu=midi_to_jianpu(m, tonic_pc),
                        kalimba_tine=None,
                        voice="strum",
                        confidence=nd["confidence"],
                        alternatives=[FingeringAlternative(**a) for a in nd["alternatives"]],
                    )
                )
                note_counter += 1
    else:
        # Select voices across quantized slices
        selected_slices: list[tuple[int, list[tuple[NoteEvent, int, str]], int]] = []
        prev_mel: Optional[int] = None
        sorted_steps = sorted(s for s in quantized_grid.keys() if s < total_steps)
        for idx, step in enumerate(sorted_steps):
            slice_notes = quantized_grid[step]
            chosen, prev_mel = _select_voices_for_slice(
                slice_notes=slice_notes,
                instrument=instrument,
                mode=mode,
                max_polyphony=max_polyphony,
                prev_melody_midi=prev_mel,
                play_low=play_low,
                play_high=play_high,
            )
            if not chosen:
                continue
            next_step = sorted_steps[idx + 1] if idx + 1 < len(sorted_steps) else total_steps
            gap_steps = max(1, next_step - step)
            avg_dur = float(np.mean([ne.end_time - ne.start_time for ne, _, _ in chosen]))
            step_sec = (60.0 / analysis.bpm) / steps_per_beat
            dur_steps = max(1, min(gap_steps, steps_per_measure, int(round(avg_dur / max(0.04, step_sec)))))
            selected_slices.append((step, chosen, dur_steps))

        if spec.is_fretted:
            resolved_slices, avg_shift = _optimize_fretboard_viterbi(
                slices=selected_slices,
                effective_open=effective_open,
                max_fret=spec.max_fret,
                comfortable_span=spec.comfortable_span,
            )
            for sl in resolved_slices:
                step = sl["step"]
                t_start = _step_to_time(step, steps_per_beat, analysis.beat_times, analysis.bpm)
                for nd in sl["notes"]:
                    ne: NoteEvent = nd["ne"]
                    m = nd["midi"]
                    dur_sec = max(0.08, float(ne.end_time - ne.start_time))
                    all_tab_notes.append(
                        TabNote(
                            id=f"n_{note_counter}",
                            step=step,
                            duration_steps=nd["duration_steps"],
                            start_time=t_start,
                            duration_sec=round(dur_sec, 4),
                            midi=m,
                            note_name=midi_to_note_name(m),
                            string=nd["string"],
                            fret=nd["fret"],
                            jianpu=midi_to_jianpu(m, tonic_pc),
                            kalimba_tine=None,
                            voice=nd["voice"],
                            confidence=nd["confidence"],
                            alternatives=[FingeringAlternative(**a) for a in nd["alternatives"]],
                        )
                    )
                    note_counter += 1
        else:
            # Kalimba / Jianpu (unfretted)
            for step, chosen, dur_steps in selected_slices:
                t_start = _step_to_time(step, steps_per_beat, analysis.beat_times, analysis.bpm)
                for ne, m, voice in chosen:
                    tine = map_midi_to_kalimba(m) if instrument == "kalimba" else None
                    sounding_m = tine["sounding_midi"] if tine else m
                    dur_sec = max(0.08, float(ne.end_time - ne.start_time))
                    all_tab_notes.append(
                        TabNote(
                            id=f"n_{note_counter}",
                            step=step,
                            duration_steps=dur_steps,
                            start_time=t_start,
                            duration_sec=round(dur_sec, 4),
                            midi=sounding_m,
                            note_name=midi_to_note_name(sounding_m),
                            string=-1,
                            fret=-1,
                            jianpu=tine["label"] if tine else midi_to_jianpu(sounding_m, tonic_pc),
                            kalimba_tine=tine,
                            voice=voice,
                            confidence=ne.confidence,
                            alternatives=[],
                        )
                    )
                    note_counter += 1

    # Assemble TabMeasure objects
    measures: list[TabMeasure] = []
    notes_by_measure: dict[int, list[TabNote]] = {}
    for tn in all_tab_notes:
        m_idx = tn.step // steps_per_measure
        notes_by_measure.setdefault(m_idx, []).append(tn)

    chords_by_measure: dict[int, list[ChordEvent]] = {}
    for ce in chord_events_all:
        chords_by_measure.setdefault(ce.measure, []).append(ce)

    for m_idx in range(total_measures):
        s0 = m_idx * steps_per_measure
        s1 = (m_idx + 1) * steps_per_measure
        t0 = _step_to_time(s0, steps_per_beat, analysis.beat_times, analysis.bpm)
        t1 = _step_to_time(s1, steps_per_beat, analysis.beat_times, analysis.bpm)
        evs = sorted(notes_by_measure.get(m_idx, []), key=lambda x: (x.step, x.string, -x.midi))
        measures.append(
            TabMeasure(
                index=m_idx,
                start_time=t0,
                end_time=t1,
                chords=chords_by_measure.get(m_idx, []),
                events=evs,
            )
        )

    # Unique Chord Diagrams
    unique_diagrams: list[ChordDiagram] = []
    seen_shapes: set[str] = set()
    if instrument in ("guitar", "ukulele"):
        for ce in chord_events_all:
            key = f"{ce.display_chord}|{ce.chord}"
            if key in seen_shapes:
                continue
            seen_shapes.add(key)
            diag = get_chord_diagram(instrument, ce.display_chord, ce.chord)
            if diag is not None:
                unique_diagrams.append(diag)
        if not unique_diagrams and chord_by_step:
            sounding = chord_by_step[0]
            shape = transpose_chord_name(sounding, -capo) if capo > 0 else sounding
            diag = get_chord_diagram(instrument, shape, sounding)
            if diag is not None:
                unique_diagrams.append(diag)

    difficulty = _compute_difficulty(
        tab_notes=all_tab_notes,
        avg_shift=avg_shift,
        is_fretted=spec.is_fretted,
        mode=mode,
    )
    strum_pattern = DEFAULT_STRUM_PATTERN_8 if steps_per_beat == 2 else DEFAULT_STRUM_PATTERN_16

    result = ArrangementResult(
        instrument=instrument,
        instrument_name=spec.name,
        tuning=tuning,
        tuning_name=tuning_spec.name,
        string_names=list(tuning_spec.string_names),
        string_open_midis=list(effective_open),
        mode=mode,
        capo=capo,
        recommended_capo=rec_capo,
        capo_reason=capo_reason,
        transpose=transpose,
        quantize=quantize,
        steps_per_measure=steps_per_measure,
        bpm=analysis.bpm,
        key=transposed_key,
        difficulty=difficulty,
        strum_pattern=strum_pattern,
        unique_chords=unique_diagrams,
        measures=measures,
        ascii_tab="",
    )
    result.ascii_tab = format_ascii_tab(result)
    return result
