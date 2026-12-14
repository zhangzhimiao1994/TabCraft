from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


EngineType = Literal["ai", "dsp", "hybrid"]
InstrumentType = Literal["guitar", "ukulele", "bass", "kalimba", "jianpu"]
ModeType = Literal["fingerstyle", "chords", "melody"]
QuantizeType = Literal["1/8", "1/16"]
StemType = Literal[
    "full",
    "guitar",
    "vocals",
    "bass",
    "piano",
    "other",
    "accompaniment",
    "drums",
]


class NoteEvent(BaseModel):
    start_time: float
    end_time: float
    midi: int
    confidence: float = 0.8
    voice: str = "auto"  # "melody" | "bass" | "harmony" | "auto"


class ChordEvent(BaseModel):
    measure: int
    beat: float
    time: float
    chord: str          # Sounding chord symbol, e.g. "D", "Bm", "F#m"
    display_chord: str  # Capo-relative chord shape name, e.g. "C", "Am"
    root: str
    quality: str


class ChordDiagram(BaseModel):
    name: str           # Shape name (what user fingers, e.g. "C")
    sounding_name: str  # Actual sounding chord (e.g. "D" with Capo 2)
    frets: list[int]    # Low-to-high string order, -1 = muted, 0 = open
    fingers: list[int]  # 0 = open/muted, 1..4 = finger
    barre: Optional[dict] = None  # {"fret": int, "from_string": int, "to_string": int}
    base_fret: int = 1


class FingeringAlternative(BaseModel):
    string: int  # 0-indexed from top line in TAB (0 = highest string)
    fret: int


class TabNote(BaseModel):
    id: str
    step: int
    duration_steps: int
    start_time: float
    duration_sec: float
    midi: int
    note_name: str
    string: int                 # 0-indexed top-to-bottom on TAB (or -1 for kalimba/jianpu)
    fret: int                   # 0..max_fret (or -1 for kalimba/jianpu)
    jianpu: str                 # e.g. "1", "5.", "3·", "#4"
    kalimba_tine: Optional[dict] = None  # {"label": "1", "index": 0, "hand": "R", "accidental": ""}
    voice: str = "melody"       # "melody" | "bass" | "harmony" | "strum"
    confidence: float = 0.8
    alternatives: list[FingeringAlternative] = Field(default_factory=list)


class TabMeasure(BaseModel):
    index: int
    start_time: float
    end_time: float
    chords: list[ChordEvent] = Field(default_factory=list)
    events: list[TabNote] = Field(default_factory=list)


class DifficultyInfo(BaseModel):
    level: int            # 1..5
    label: str            # e.g. "入门友好", "进阶指弹"
    max_fret: int
    open_string_ratio: float
    avg_shift: float


class ArrangementResult(BaseModel):
    instrument: InstrumentType
    instrument_name: str
    tuning: str
    tuning_name: str
    string_names: list[str]
    string_open_midis: list[int]
    mode: ModeType
    capo: int
    recommended_capo: int
    capo_reason: str
    transpose: int
    quantize: QuantizeType
    steps_per_measure: int
    bpm: float
    key: str
    difficulty: DifficultyInfo
    strum_pattern: list[str]
    unique_chords: list[ChordDiagram]
    measures: list[TabMeasure]
    ascii_tab: str


class ArrangeRequest(BaseModel):
    instrument: InstrumentType = "guitar"
    tuning: str = "standard"
    mode: ModeType = "fingerstyle"
    capo: int = Field(default=0, ge=0, le=10)
    transpose: int = Field(default=0, ge=-12, le=12)
    quantize: QuantizeType = "1/8"
    sensitivity: float = Field(default=0.5, ge=0.05, le=0.95)
    max_polyphony: int = Field(default=4, ge=1, le=6)


class StemInfo(BaseModel):
    id: StemType
    label: str
    short_label: str
    description: str
    energy_ratio: float
    transcribable: bool = True
    audio_url: str


class SwitchStemRequest(BaseModel):
    stem: StemType
    instrument: Optional[InstrumentType] = None
    tuning: Optional[str] = None
    mode: Optional[ModeType] = None
    capo: Optional[int] = Field(default=None, ge=0, le=10)
    transpose: Optional[int] = Field(default=None, ge=-12, le=12)
    quantize: Optional[QuantizeType] = None
    sensitivity: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    max_polyphony: Optional[int] = Field(default=None, ge=1, le=6)


class NotePatchRequest(BaseModel):
    note_id: str
    string: Optional[int] = None
    fret: Optional[int] = None
    delete: bool = False


class DemoTrackInfo(BaseModel):
    id: str
    title: str
    subtitle: str
    duration: float
    bpm: float
    key: str
    recommended_instrument: InstrumentType
    tags: list[str]
    audio_url: str


class TranscribeResponse(BaseModel):
    job_id: str
    title: str
    duration: float
    trim_start: float
    trim_end: float
    engine: EngineType
    bpm: float
    key: str
    key_confidence: float
    note_count: int
    waveform: list[float]
    audio_url: str
    active_audio_url: str
    stem_separation_used: bool = False
    active_stem: StemType = "full"
    available_stems: list[StemInfo] = Field(default_factory=list)
    arrangement: ArrangementResult
