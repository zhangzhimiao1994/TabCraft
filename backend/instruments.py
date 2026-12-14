from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from backend.models import ChordDiagram


NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

ENHARMONIC_TO_PC = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}


@dataclass(frozen=True)
class TuningSpec:
    id: str
    name: str
    string_names: list[str]      # Top-to-bottom on TAB (String 1 = highest line on TAB)
    open_midis: list[int]        # Corresponding MIDI pitches for each string


@dataclass(frozen=True)
class InstrumentSpec:
    id: str
    name: str
    short_name: str
    subtitle: str
    num_strings: int
    max_fret: int
    comfortable_span: int
    default_polyphony: int
    supports_capo: bool
    is_fretted: bool
    midi_program: int
    default_tuning: str
    tunings: dict[str, TuningSpec]


INSTRUMENTS: dict[str, InstrumentSpec] = {
    "guitar": InstrumentSpec(
        id="guitar",
        name="民谣 / 古典吉他 (6弦)",
        short_name="吉他",
        subtitle="6弦六线谱 · 指弹 / 弹唱和弦",
        num_strings=6,
        max_fret=15,
        comfortable_span=4,
        default_polyphony=4,
        supports_capo=True,
        is_fretted=True,
        midi_program=24,  # Acoustic Guitar (nylon)
        default_tuning="standard",
        tunings={
            "standard": TuningSpec(
                id="standard",
                name="标准调弦 (E A D G B e)",
                string_names=["e", "B", "G", "D", "A", "E"],
                open_midis=[64, 59, 55, 50, 45, 40],
            ),
            "drop_d": TuningSpec(
                id="drop_d",
                name="Drop D (D A D G B e)",
                string_names=["e", "B", "G", "D", "A", "D"],
                open_midis=[64, 59, 55, 50, 45, 38],
            ),
            "half_step_down": TuningSpec(
                id="half_step_down",
                name="降半音 (Eb Ab Db Gb Bb eb)",
                string_names=["eb", "Bb", "Gb", "Db", "Ab", "Eb"],
                open_midis=[63, 58, 54, 49, 44, 39],
            ),
            "open_g": TuningSpec(
                id="open_g",
                name="Open G (D G D G B d)",
                string_names=["d", "B", "G", "D", "G", "D"],
                open_midis=[62, 59, 55, 50, 43, 38],
            ),
        },
    ),
    "ukulele": InstrumentSpec(
        id="ukulele",
        name="尤克里里 (4弦)",
        short_name="尤克里里",
        subtitle="4弦四线谱 · High-G / Low-G / Baritone",
        num_strings=4,
        max_fret=12,
        comfortable_span=4,
        default_polyphony=3,
        supports_capo=True,
        is_fretted=True,
        midi_program=25,  # Steel / bright acoustic pluck
        default_tuning="high_g",
        tunings={
            "high_g": TuningSpec(
                id="high_g",
                name="标准 High-G (G C E A)",
                string_names=["A", "E", "C", "G"],
                open_midis=[69, 64, 60, 67],  # Re-entrant High-G!
            ),
            "low_g": TuningSpec(
                id="low_g",
                name="Low-G 独奏 (g C E A)",
                string_names=["A", "E", "C", "g"],
                open_midis=[69, 64, 60, 55],
            ),
            "baritone": TuningSpec(
                id="baritone",
                name="中音 Baritone (D G B E)",
                string_names=["E", "B", "G", "D"],
                open_midis=[64, 59, 55, 50],
            ),
        },
    ),
    "bass": InstrumentSpec(
        id="bass",
        name="电贝斯 (4弦)",
        short_name="贝斯",
        subtitle="4弦低音谱 · 自动提取贝斯声部",
        num_strings=4,
        max_fret=15,
        comfortable_span=4,
        default_polyphony=1,
        supports_capo=False,
        is_fretted=True,
        midi_program=33,  # Electric Bass (finger)
        default_tuning="standard",
        tunings={
            "standard": TuningSpec(
                id="standard",
                name="标准四弦 (E A D G)",
                string_names=["G", "D", "A", "E"],
                open_midis=[43, 38, 33, 28],
            ),
            "drop_d": TuningSpec(
                id="drop_d",
                name="Drop D (D A D G)",
                string_names=["G", "D", "A", "D"],
                open_midis=[43, 38, 33, 26],
            ),
        },
    ),
    "kalimba": InstrumentSpec(
        id="kalimba",
        name="卡林巴拇指琴 (17键 C调)",
        short_name="卡林巴",
        subtitle="17音音键图 · 左右拇指交替编号",
        num_strings=0,
        max_fret=0,
        comfortable_span=0,
        default_polyphony=2,
        supports_capo=False,
        is_fretted=False,
        midi_program=108,  # Kalimba
        default_tuning="c_major_17",
        tunings={
            "c_major_17": TuningSpec(
                id="c_major_17",
                name="17键 C大调 (C4–E6)",
                string_names=[],
                open_midis=[],
            ),
        },
    ),
    "jianpu": InstrumentSpec(
        id="jianpu",
        name="数字简谱 / 钢琴谱",
        short_name="简谱/钢琴",
        subtitle="通用首调简谱 + 88键音高视图",
        num_strings=0,
        max_fret=0,
        comfortable_span=0,
        default_polyphony=4,
        supports_capo=False,
        is_fretted=False,
        midi_program=0,  # Acoustic Grand Piano
        default_tuning="movable_do",
        tunings={
            "movable_do": TuningSpec(
                id="movable_do",
                name="首调简谱 (1=主音)",
                string_names=[],
                open_midis=[],
            ),
            "fixed_c": TuningSpec(
                id="fixed_c",
                name="固定调 C调 (1=C)",
                string_names=[],
                open_midis=[],
            ),
        },
    ),
}


# 17-Key C Major Kalimba physical tine layout (left to right: -8 to +8)
# Alternating layout from center C4 (index 0):
# Center: 0 -> C4 (1, R)
# -1 -> D4 (2, L), +1 -> E4 (3, R)
# -2 -> F4 (4, L), +2 -> G4 (5, R)
# ...
KALIMBA_TINES: list[dict] = [
    {"index": -8, "midi": 86, "label": "2°°", "note": "D6", "hand": "L"},
    {"index": -7, "midi": 83, "label": "7°",  "note": "B5", "hand": "L"},
    {"index": -6, "midi": 79, "label": "5°",  "note": "G5", "hand": "L"},
    {"index": -5, "midi": 76, "label": "3°",  "note": "E5", "hand": "L"},
    {"index": -4, "midi": 72, "label": "1°",  "note": "C5", "hand": "L"},
    {"index": -3, "midi": 69, "label": "6",   "note": "A4", "hand": "L"},
    {"index": -2, "midi": 65, "label": "4",   "note": "F4", "hand": "L"},
    {"index": -1, "midi": 62, "label": "2",   "note": "D4", "hand": "L"},
    {"index":  0, "midi": 60, "label": "1",   "note": "C4", "hand": "R"},
    {"index":  1, "midi": 64, "label": "3",   "note": "E4", "hand": "R"},
    {"index":  2, "midi": 67, "label": "5",   "note": "G4", "hand": "R"},
    {"index":  3, "midi": 71, "label": "7",   "note": "B4", "hand": "R"},
    {"index":  4, "midi": 74, "label": "2°",  "note": "D5", "hand": "R"},
    {"index":  5, "midi": 77, "label": "4°",  "note": "F5", "hand": "R"},
    {"index":  6, "midi": 81, "label": "6°",  "note": "A5", "hand": "R"},
    {"index":  7, "midi": 84, "label": "1°°", "note": "C6", "hand": "R"},
    {"index":  8, "midi": 88, "label": "3°°", "note": "E6", "hand": "R"},
]

KALIMBA_MIDI_MAP: dict[int, dict] = {t["midi"]: t for t in KALIMBA_TINES}


def midi_to_note_name(midi: int, prefer_flat: bool = False) -> str:
    pc = int(midi) % 12
    octave = (int(midi) // 12) - 1
    names = NOTE_NAMES_FLAT if prefer_flat else NOTE_NAMES_SHARP
    return f"{names[pc]}{octave}"


def key_to_tonic_pc(key_str: str) -> int:
    if not key_str:
        return 0
    root_part = key_str.strip().split()[0]
    return ENHARMONIC_TO_PC.get(root_part, 0)


def midi_to_jianpu(midi: int, tonic_pc: int = 0) -> str:
    """Convert MIDI pitch to numbered notation relative to tonic_pc (C4=60 reference)."""
    # Relative semitones to tonic in octave around middle C (C4 = 60)
    ref_tonic = 60 + (tonic_pc % 12)
    if ref_tonic > 66:  # keep tonic anchor around middle register (F#4 -> F#3..F4)
        ref_tonic -= 12
    rel = int(midi) - ref_tonic
    octave_shift = rel // 12
    degree_semi = rel % 12

    # Major scale semitone mapping with sharp accidentals
    semi_to_deg = {
        0: "1",
        1: "#1",
        2: "2",
        3: "#2",
        4: "3",
        5: "4",
        6: "#4",
        7: "5",
        8: "#5",
        9: "6",
        10: "#6",
        11: "7",
    }
    deg = semi_to_deg[degree_semi]
    if octave_shift > 0:
        dots = "·" * min(octave_shift, 2)
        return f"{deg}{dots}"
    elif octave_shift < 0:
        dots = "." * min(-octave_shift, 2)
        return f"{deg}{dots}"
    return deg


def map_midi_to_kalimba(midi: int) -> dict:
    """Map a MIDI pitch to nearest C-major 17-key kalimba tine."""
    folded = int(midi)
    while folded < 60:
        folded += 12
    while folded > 88:
        folded -= 12
    if folded in KALIMBA_MIDI_MAP:
        t = KALIMBA_MIDI_MAP[folded]
        return {**t, "accidental": "", "sounding_midi": folded}
    # Non-diatonic: snap down 1 semitone and mark '#'
    lower = folded - 1
    if lower in KALIMBA_MIDI_MAP:
        t = KALIMBA_MIDI_MAP[lower]
        return {**t, "label": f"#{t['label']}", "accidental": "#", "sounding_midi": folded}
    # Fallback closest
    closest = min(KALIMBA_TINES, key=lambda x: abs(x["midi"] - folded))
    return {**closest, "accidental": "~", "sounding_midi": closest["midi"]}


def parse_chord_name(chord_name: str) -> tuple[int, str]:
    """Parse 'F#m7' -> (6, 'm7')."""
    s = chord_name.strip()
    if not s or s == "N":
        return 0, ""
    if len(s) >= 2 and s[1] in ("#", "b"):
        root_str = s[:2]
        quality = s[2:]
    else:
        root_str = s[:1]
        quality = s[1:]
    return ENHARMONIC_TO_PC.get(root_str, 0), quality


GUITAR_CHORD_ROOTS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def transpose_chord_name(chord_name: str, semitones: int, prefer_flat: bool = False) -> str:
    if not chord_name or chord_name == "N":
        return chord_name
    pc, quality = parse_chord_name(chord_name)
    new_pc = (pc + semitones) % 12
    names = NOTE_NAMES_FLAT if prefer_flat else GUITAR_CHORD_ROOTS
    return f"{names[new_pc]}{quality}"


# ---------------------------------------------------------------------------
# Chord Fingering Libraries
# Frets ordered low-string to high-string (diagram left-to-right):
#   Guitar: [E2, A2, D3, G3, B3, e4] (6 elements)
#   Ukulele: [G4, C4, E4, A4]        (4 elements)
# ---------------------------------------------------------------------------

GUITAR_OPEN_CHORDS: dict[str, dict] = {
    "C":     {"frets": [-1, 3, 2, 0, 1, 0], "fingers": [0, 3, 2, 0, 1, 0], "barre": None, "base_fret": 1},
    "Cmaj7": {"frets": [-1, 3, 2, 0, 0, 0], "fingers": [0, 3, 2, 0, 0, 0], "barre": None, "base_fret": 1},
    "C7":    {"frets": [-1, 3, 2, 3, 1, 0], "fingers": [0, 3, 2, 4, 1, 0], "barre": None, "base_fret": 1},
    "G":     {"frets": [3, 2, 0, 0, 0, 3],  "fingers": [2, 1, 0, 0, 0, 3], "barre": None, "base_fret": 1},
    "G7":    {"frets": [3, 2, 0, 0, 0, 1],  "fingers": [3, 2, 0, 0, 0, 1], "barre": None, "base_fret": 1},
    "Gmaj7": {"frets": [3, 2, 0, 0, 0, 2],  "fingers": [3, 1, 0, 0, 0, 2], "barre": None, "base_fret": 1},
    "D":     {"frets": [-1, -1, 0, 2, 3, 2], "fingers": [0, 0, 0, 1, 3, 2], "barre": None, "base_fret": 1},
    "Dm":    {"frets": [-1, -1, 0, 2, 3, 1], "fingers": [0, 0, 0, 2, 3, 1], "barre": None, "base_fret": 1},
    "D7":    {"frets": [-1, -1, 0, 2, 1, 2], "fingers": [0, 0, 0, 2, 1, 3], "barre": None, "base_fret": 1},
    "Dm7":   {"frets": [-1, -1, 0, 2, 1, 1], "fingers": [0, 0, 0, 2, 1, 1], "barre": {"fret": 1, "from_string": 4, "to_string": 5}, "base_fret": 1},
    "Dmaj7": {"frets": [-1, -1, 0, 2, 2, 2], "fingers": [0, 0, 0, 1, 1, 1], "barre": {"fret": 2, "from_string": 3, "to_string": 5}, "base_fret": 1},
    "A":     {"frets": [-1, 0, 2, 2, 2, 0],  "fingers": [0, 0, 1, 2, 3, 0], "barre": None, "base_fret": 1},
    "Am":    {"frets": [-1, 0, 2, 2, 1, 0],  "fingers": [0, 0, 2, 3, 1, 0], "barre": None, "base_fret": 1},
    "A7":    {"frets": [-1, 0, 2, 0, 2, 0],  "fingers": [0, 0, 2, 0, 3, 0], "barre": None, "base_fret": 1},
    "Am7":   {"frets": [-1, 0, 2, 0, 1, 0],  "fingers": [0, 0, 2, 0, 1, 0], "barre": None, "base_fret": 1},
    "Amaj7": {"frets": [-1, 0, 2, 1, 2, 0],  "fingers": [0, 0, 2, 1, 3, 0], "barre": None, "base_fret": 1},
    "E":     {"frets": [0, 2, 2, 1, 0, 0],   "fingers": [0, 2, 3, 1, 0, 0], "barre": None, "base_fret": 1},
    "Em":    {"frets": [0, 2, 2, 0, 0, 0],   "fingers": [0, 2, 3, 0, 0, 0], "barre": None, "base_fret": 1},
    "E7":    {"frets": [0, 2, 0, 1, 0, 0],   "fingers": [0, 2, 0, 1, 0, 0], "barre": None, "base_fret": 1},
    "Em7":   {"frets": [0, 2, 2, 0, 3, 0],   "fingers": [0, 1, 2, 0, 4, 0], "barre": None, "base_fret": 1},
    "F":     {"frets": [1, 3, 3, 2, 1, 1],   "fingers": [1, 3, 4, 2, 1, 1], "barre": {"fret": 1, "from_string": 0, "to_string": 5}, "base_fret": 1},
    "Fmaj7": {"frets": [-1, -1, 3, 2, 1, 0], "fingers": [0, 0, 3, 2, 1, 0], "barre": None, "base_fret": 1},
    "Bm":    {"frets": [-1, 2, 4, 4, 3, 2],  "fingers": [0, 1, 3, 4, 2, 1], "barre": {"fret": 2, "from_string": 1, "to_string": 5}, "base_fret": 1},
    "B7":    {"frets": [-1, 2, 1, 2, 0, 2],  "fingers": [0, 2, 1, 3, 0, 4], "barre": None, "base_fret": 1},
    "Bb":    {"frets": [-1, 1, 3, 3, 3, 1],  "fingers": [0, 1, 2, 3, 4, 1], "barre": {"fret": 1, "from_string": 1, "to_string": 5}, "base_fret": 1},
}

UKULELE_OPEN_CHORDS: dict[str, dict] = {
    "C":     {"frets": [0, 0, 0, 3], "fingers": [0, 0, 0, 3], "barre": None, "base_fret": 1},
    "Cm":    {"frets": [0, 3, 3, 3], "fingers": [0, 1, 2, 3], "barre": None, "base_fret": 1},
    "C7":    {"frets": [0, 0, 0, 1], "fingers": [0, 0, 0, 1], "barre": None, "base_fret": 1},
    "Cm7":   {"frets": [3, 3, 3, 3], "fingers": [1, 1, 1, 1], "barre": {"fret": 3, "from_string": 0, "to_string": 3}, "base_fret": 1},
    "Cmaj7": {"frets": [0, 0, 0, 2], "fingers": [0, 0, 0, 2], "barre": None, "base_fret": 1},
    "G":     {"frets": [0, 2, 3, 2], "fingers": [0, 1, 3, 2], "barre": None, "base_fret": 1},
    "Gm":    {"frets": [0, 2, 3, 1], "fingers": [0, 2, 3, 1], "barre": None, "base_fret": 1},
    "G7":    {"frets": [0, 2, 1, 2], "fingers": [0, 2, 1, 3], "barre": None, "base_fret": 1},
    "Gm7":   {"frets": [0, 2, 1, 1], "fingers": [0, 2, 1, 1], "barre": {"fret": 1, "from_string": 2, "to_string": 3}, "base_fret": 1},
    "Gmaj7": {"frets": [0, 2, 2, 2], "fingers": [0, 1, 2, 3], "barre": None, "base_fret": 1},
    "D":     {"frets": [2, 2, 2, 0], "fingers": [1, 2, 3, 0], "barre": None, "base_fret": 1},
    "Dm":    {"frets": [2, 2, 1, 0], "fingers": [2, 3, 1, 0], "barre": None, "base_fret": 1},
    "D7":    {"frets": [2, 2, 2, 3], "fingers": [1, 1, 1, 2], "barre": {"fret": 2, "from_string": 0, "to_string": 2}, "base_fret": 1},
    "Dm7":   {"frets": [2, 2, 1, 3], "fingers": [2, 3, 1, 4], "barre": None, "base_fret": 1},
    "Dmaj7": {"frets": [2, 2, 2, 4], "fingers": [1, 1, 1, 3], "barre": {"fret": 2, "from_string": 0, "to_string": 2}, "base_fret": 1},
    "A":     {"frets": [2, 1, 0, 0], "fingers": [2, 1, 0, 0], "barre": None, "base_fret": 1},
    "Am":    {"frets": [2, 0, 0, 0], "fingers": [2, 0, 0, 0], "barre": None, "base_fret": 1},
    "A7":    {"frets": [0, 1, 0, 0], "fingers": [0, 1, 0, 0], "barre": None, "base_fret": 1},
    "Am7":   {"frets": [0, 0, 0, 0], "fingers": [0, 0, 0, 0], "barre": None, "base_fret": 1},
    "Amaj7": {"frets": [1, 1, 0, 0], "fingers": [1, 2, 0, 0], "barre": None, "base_fret": 1},
    "E":     {"frets": [4, 4, 4, 2], "fingers": [2, 3, 4, 1], "barre": None, "base_fret": 1},
    "Em":    {"frets": [0, 4, 3, 2], "fingers": [0, 3, 2, 1], "barre": None, "base_fret": 1},
    "E7":    {"frets": [1, 2, 0, 2], "fingers": [1, 2, 0, 3], "barre": None, "base_fret": 1},
    "Em7":   {"frets": [0, 2, 0, 2], "fingers": [0, 1, 0, 2], "barre": None, "base_fret": 1},
    "Emaj7": {"frets": [1, 3, 0, 2], "fingers": [1, 3, 0, 2], "barre": None, "base_fret": 1},
    "F":     {"frets": [2, 0, 1, 0], "fingers": [2, 0, 1, 0], "barre": None, "base_fret": 1},
    "Fm":    {"frets": [1, 0, 1, 3], "fingers": [1, 0, 2, 4], "barre": None, "base_fret": 1},
    "F7":    {"frets": [2, 3, 1, 3], "fingers": [2, 3, 1, 4], "barre": None, "base_fret": 1},
    "Fm7":   {"frets": [1, 3, 1, 3], "fingers": [1, 3, 2, 4], "barre": None, "base_fret": 1},
    "Fmaj7": {"frets": [2, 4, 1, 3], "fingers": [2, 4, 1, 3], "barre": None, "base_fret": 1},
    "B":     {"frets": [4, 3, 2, 2], "fingers": [3, 2, 1, 1], "barre": {"fret": 2, "from_string": 2, "to_string": 3}, "base_fret": 1},
    "Bm":    {"frets": [4, 2, 2, 2], "fingers": [3, 1, 1, 1], "barre": {"fret": 2, "from_string": 1, "to_string": 3}, "base_fret": 1},
    "B7":    {"frets": [2, 3, 2, 2], "fingers": [1, 2, 1, 1], "barre": {"fret": 2, "from_string": 0, "to_string": 3}, "base_fret": 1},
    "Bb":    {"frets": [3, 2, 1, 1], "fingers": [3, 2, 1, 1], "barre": {"fret": 1, "from_string": 2, "to_string": 3}, "base_fret": 1},
    "Bbm":   {"frets": [3, 1, 1, 1], "fingers": [3, 1, 1, 1], "barre": {"fret": 1, "from_string": 1, "to_string": 3}, "base_fret": 1},
    "Bb7":   {"frets": [1, 2, 1, 1], "fingers": [1, 2, 1, 1], "barre": {"fret": 1, "from_string": 0, "to_string": 3}, "base_fret": 1},
}


def _normalize_chord_for_lookup(chord_name: str) -> tuple[int, str, str]:
    pc, quality = parse_chord_name(chord_name)
    canonical = f"{NOTE_NAMES_SHARP[pc]}{quality}"
    return pc, quality, canonical


def _guitar_barre_shape(pc: int, quality: str) -> dict:
    """Generate E-shape or A-shape movable barre chord for any root/quality."""
    # E-shape roots: F=5 (fret 1), F#=6 (2), G=7 (3), G#=8 (4), A=9 (5)...
    e_fret = (pc - 4) % 12
    a_fret = (pc - 9) % 12
    use_a_shape = (a_fret > 0 and a_fret <= 7 and (e_fret == 0 or a_fret < e_fret))

    if not use_a_shape:
        f = e_fret if e_fret > 0 else 12
        templates = {
            "":     ([0, 2, 2, 1, 0, 0], [1, 3, 4, 2, 1, 1]),
            "m":    ([0, 2, 2, 0, 0, 0], [1, 3, 4, 1, 1, 1]),
            "7":    ([0, 2, 0, 1, 0, 0], [1, 3, 1, 2, 1, 1]),
            "m7":   ([0, 2, 0, 0, 0, 0], [1, 3, 1, 1, 1, 1]),
            "maj7": ([0, 2, 1, 1, 0, 0], [1, 4, 2, 3, 1, 1]),
        }
        offsets, fingers = templates.get(quality, templates[""])
        frets = [f + o for o in offsets]
        base = f if f > 1 else 1
        return {
            "frets": frets,
            "fingers": fingers,
            "barre": {"fret": f, "from_string": 0, "to_string": 5},
            "base_fret": base,
        }
    else:
        f = a_fret
        templates = {
            "":     ([-1, 0, 2, 2, 2, 0], [0, 1, 2, 3, 4, 1]),
            "m":    ([-1, 0, 2, 2, 1, 0], [0, 1, 3, 4, 2, 1]),
            "7":    ([-1, 0, 2, 0, 2, 0], [0, 1, 3, 1, 4, 1]),
            "m7":   ([-1, 0, 2, 0, 1, 0], [0, 1, 3, 1, 2, 1]),
            "maj7": ([-1, 0, 2, 1, 2, 0], [0, 1, 3, 2, 4, 1]),
        }
        offsets, fingers = templates.get(quality, templates[""])
        frets = [-1 if o < 0 else f + o for o in offsets]
        base = f if f > 1 else 1
        return {
            "frets": frets,
            "fingers": fingers,
            "barre": {"fret": f, "from_string": 1, "to_string": 5},
            "base_fret": base,
        }


def _ukulele_movable_shape(pc: int, quality: str) -> dict:
    """Shift nearest standard ukulele chord shape (C, F, A, or Bb)."""
    # A-shape (pc=9): [2, 1, 0, 0], C-shape (pc=0): [0, 0, 0, 3]
    c_shift = (pc - 0) % 12
    a_shift = (pc - 9) % 12
    if c_shift <= 5:
        shift = c_shift
        templates = {
            "":     ([0, 0, 0, 3], [1, 1, 1, 4]),
            "m":    ([0, 3, 3, 3], [1, 2, 3, 4]),
            "7":    ([0, 0, 0, 1], [1, 1, 1, 2]),
            "m7":   ([0, 0, 0, 0], [1, 1, 1, 1]),
            "maj7": ([0, 0, 0, 2], [1, 1, 1, 3]),
        }
    else:
        shift = a_shift
        templates = {
            "":     ([2, 1, 0, 0], [3, 2, 1, 1]),
            "m":    ([2, 0, 0, 0], [3, 1, 1, 1]),
            "7":    ([0, 1, 0, 0], [1, 2, 1, 1]),
            "m7":   ([0, 0, 0, 0], [1, 1, 1, 1]),
            "maj7": ([1, 1, 0, 0], [2, 3, 1, 1]),
        }
    offsets, fingers = templates.get(quality, templates[""])
    frets = [shift + o for o in offsets]
    base = shift if shift > 1 else 1
    barre = {"fret": shift, "from_string": 0, "to_string": 3} if shift > 0 else None
    return {"frets": frets, "fingers": fingers, "barre": barre, "base_fret": base}


def get_chord_diagram(
    instrument: str,
    shape_name: str,
    sounding_name: Optional[str] = None,
) -> Optional[ChordDiagram]:
    """Return SVG-ready ChordDiagram for guitar or ukulele."""
    if instrument not in ("guitar", "ukulele"):
        return None
    if not shape_name or shape_name == "N":
        return None

    sounding = sounding_name or shape_name
    pc, quality, canonical = _normalize_chord_for_lookup(shape_name)
    # Also try direct alias lookup (e.g. Bb vs A#)
    alias_map = {"A#": "Bb", "C#": "Db", "D#": "Eb", "G#": "Ab", "F#": "Gb"}
    alt_name = f"{alias_map.get(NOTE_NAMES_SHARP[pc], NOTE_NAMES_SHARP[pc])}{quality}"

    if instrument == "guitar":
        spec = GUITAR_OPEN_CHORDS.get(shape_name) or GUITAR_OPEN_CHORDS.get(canonical) or GUITAR_OPEN_CHORDS.get(alt_name)
        if spec is None:
            spec = _guitar_barre_shape(pc, quality)
    else:
        spec = UKULELE_OPEN_CHORDS.get(shape_name) or UKULELE_OPEN_CHORDS.get(canonical) or UKULELE_OPEN_CHORDS.get(alt_name)
        if spec is None:
            spec = _ukulele_movable_shape(pc, quality)

    return ChordDiagram(
        name=shape_name,
        sounding_name=sounding,
        frets=list(spec["frets"]),
        fingers=list(spec["fingers"]),
        barre=spec.get("barre"),
        base_fret=spec.get("base_fret", 1),
    )


def get_chord_pitch_classes(chord_name: str) -> list[int]:
    if not chord_name or chord_name == "N":
        return [0, 4, 7]
    pc, quality = parse_chord_name(chord_name)
    if quality == "m":
        intervals = [0, 3, 7]
    elif quality == "7":
        intervals = [0, 4, 7, 10]
    elif quality == "m7":
        intervals = [0, 3, 7, 10]
    elif quality == "maj7":
        intervals = [0, 4, 7, 11]
    else:
        intervals = [0, 4, 7]
    return [(pc + iv) % 12 for iv in intervals]
