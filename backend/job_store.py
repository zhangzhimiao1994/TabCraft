from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import uuid

import numpy as np

from backend.arranger import _compute_difficulty
from backend.exporters import format_ascii_tab
from backend.instruments import INSTRUMENTS, key_to_tonic_pc, midi_to_jianpu, midi_to_note_name
from backend.models import ArrangementResult, EngineType, NoteEvent, NotePatchRequest, StemInfo
from backend.music_analysis import MusicAnalysis


@dataclass
class StemTranscriptionCache:
    raw_notes: list[NoteEvent]
    ai_frames: Optional[np.ndarray] = None
    ai_onsets: Optional[np.ndarray] = None
    dsp_notes: Optional[list[NoteEvent]] = None
    waveform: list[float] = field(default_factory=list)


@dataclass
class JobRecord:
    job_id: str
    title: str
    audio_path: Path
    duration: float
    trim_start: float
    trim_end: float
    engine: EngineType
    waveform: list[float]
    analysis: MusicAnalysis
    raw_notes: list[NoteEvent]
    arrangement: ArrangementResult
    # Optional cached neural activation matrices for instant sensitivity re-decoding
    ai_frames: Optional[np.ndarray] = None
    ai_onsets: Optional[np.ndarray] = None
    dsp_notes: Optional[list[NoteEvent]] = None
    # Demucs 6-stem separation & per-stem transcription cache
    stereo_audio_path: Optional[Path] = None
    stems_dir: Optional[Path] = None
    stem_separation_used: bool = False
    active_stem: str = "full"
    available_stems: list[StemInfo] = field(default_factory=list)
    stem_caches: dict[str, StemTranscriptionCache] = field(default_factory=dict)


class JobStore:
    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.jobs_dir = self.base_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, JobRecord] = {}

    def new_job_id(self) -> str:
        return uuid.uuid4().hex[:12]

    def job_dir(self, job_id: str) -> Path:
        d = self.jobs_dir / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def put(self, record: JobRecord) -> None:
        self._jobs[record.job_id] = record

    def get(self, job_id: str) -> Optional[JobRecord]:
        return self._jobs.get(job_id)

    def patch_note(self, job_id: str, req: NotePatchRequest) -> ArrangementResult:
        rec = self._jobs.get(job_id)
        if rec is None:
            raise KeyError("未找到对应的扒谱任务")

        arr = rec.arrangement
        spec = INSTRUMENTS.get(arr.instrument, INSTRUMENTS["guitar"])
        tonic_pc = (
            0
            if (arr.instrument == "jianpu" and arr.tuning == "fixed_c")
            else key_to_tonic_pc(arr.key)
        )

        found = False
        all_notes = []
        for m in arr.measures:
            new_events = []
            for ev in m.events:
                if ev.id == req.note_id:
                    found = True
                    if req.delete:
                        continue
                    if spec.is_fretted and req.string is not None and req.fret is not None:
                        if 0 <= req.string < len(arr.string_open_midis) and 0 <= req.fret <= spec.max_fret:
                            ev.string = req.string
                            ev.fret = req.fret
                            ev.midi = arr.string_open_midis[req.string] + req.fret
                            ev.note_name = midi_to_note_name(ev.midi)
                            ev.jianpu = midi_to_jianpu(ev.midi, tonic_pc)
                new_events.append(ev)
            m.events = sorted(new_events, key=lambda x: (x.step, x.string, -x.midi))
            all_notes.extend(m.events)

        if not found:
            raise KeyError("未找到指定的音符")

        arr.difficulty = _compute_difficulty(
            tab_notes=all_notes,
            avg_shift=arr.difficulty.avg_shift,
            is_fretted=spec.is_fretted,
            mode=arr.mode,
        )
        arr.ascii_tab = format_ascii_tab(arr, title=rec.title)
        return arr
