from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import shutil
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np

from backend.arranger import build_arrangement
from backend.audio_io import (
    compute_waveform_peaks,
    decode_audio_file,
    decode_audio_stereo,
    ensure_demo_tracks,
    save_wav,
)
from backend.exporters import export_midi, export_musicxml, format_ascii_tab
from backend.instruments import INSTRUMENTS
from backend.job_store import JobRecord, JobStore, StemTranscriptionCache
from backend.models import (
    ArrangeRequest,
    ArrangementResult,
    DemoTrackInfo,
    NoteEvent,
    NotePatchRequest,
    StemInfo,
    SwitchStemRequest,
    TranscribeResponse,
)
from backend.music_analysis import analyze_music
from backend.stem_separator import (
    VALID_STEM_FILES,
    _resample_stereo,
    create_stem_separator,
)
from backend.transcriber_ai import BasicPitchONNXTranscriber
from backend.transcriber_dsp import DSPTranscriber, merge_hybrid_notes


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
DATA_DIR = BASE_DIR / "data"
DEMOS_DIR = DATA_DIR / "demos"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB

TRANSCRIBABLE_STEMS = {"guitar", "vocals", "bass", "piano", "accompaniment", "other", "full"}

store = JobStore(DATA_DIR)
ai_transcriber = BasicPitchONNXTranscriber()
dsp_transcriber = DSPTranscriber()
stem_separator = create_stem_separator()
_demo_catalog: list[DemoTrackInfo] = []


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    global _demo_catalog
    _demo_catalog = ensure_demo_tracks(DEMOS_DIR)
    yield


app = FastAPI(title="TabCraft 弦谱工坊", version="1.1.0", lifespan=_lifespan)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _get_demos() -> list[DemoTrackInfo]:
    global _demo_catalog
    if not _demo_catalog:
        _demo_catalog = ensure_demo_tracks(DEMOS_DIR)
    return _demo_catalog


def _resolve_eff_engine(engine: str) -> str:
    if engine in ("ai", "hybrid") and not ai_transcriber.is_available():
        return "dsp"
    return engine if engine in ("ai", "dsp", "hybrid") else "ai"


def _transcribe_mono_audio(
    audio_22k: np.ndarray,
    sr: int,
    eff_engine: str,
    sensitivity: float,
    y_harm: Optional[np.ndarray] = None,
) -> StemTranscriptionCache:
    ai_frames = None
    ai_onsets = None
    dsp_notes: Optional[list[NoteEvent]] = None

    if eff_engine == "ai":
        ai_frames, ai_onsets = ai_transcriber.predict_activations(audio_22k, sr)
        raw_notes = ai_transcriber.decode_activations(ai_frames, ai_onsets, sensitivity=sensitivity)
    elif eff_engine == "hybrid":
        ai_frames, ai_onsets = ai_transcriber.predict_activations(audio_22k, sr)
        ai_notes = ai_transcriber.decode_activations(ai_frames, ai_onsets, sensitivity=sensitivity)
        dsp_notes = dsp_transcriber.transcribe(audio_22k, sr, sensitivity=0.85, y_harm=y_harm)
        raw_notes = merge_hybrid_notes(ai_notes, dsp_notes)
    else:
        dsp_notes = dsp_transcriber.transcribe(audio_22k, sr, sensitivity=0.85, y_harm=y_harm)
        raw_notes = dsp_transcriber.transcribe(audio_22k, sr, sensitivity=sensitivity, y_harm=y_harm)

    return StemTranscriptionCache(
        raw_notes=raw_notes,
        ai_frames=ai_frames,
        ai_onsets=ai_onsets,
        dsp_notes=dsp_notes,
        waveform=compute_waveform_peaks(audio_22k, num_bars=200),
    )


def _apply_stem_cache_to_record(rec: JobRecord, stem_id: str) -> None:
    cache = rec.stem_caches[stem_id]
    rec.active_stem = stem_id
    rec.raw_notes = cache.raw_notes
    rec.ai_frames = cache.ai_frames
    rec.ai_onsets = cache.ai_onsets
    rec.dsp_notes = cache.dsp_notes
    if cache.waveform:
        rec.waveform = cache.waveform


def _build_transcribe_response(rec: JobRecord) -> TranscribeResponse:
    base_audio_url = f"/api/jobs/{rec.job_id}/audio"
    if rec.stem_separation_used and rec.active_stem != "full":
        active_audio_url = f"/api/jobs/{rec.job_id}/stems/{rec.active_stem}"
    else:
        active_audio_url = base_audio_url

    return TranscribeResponse(
        job_id=rec.job_id,
        title=rec.title,
        duration=rec.duration,
        trim_start=rec.trim_start,
        trim_end=rec.trim_end,
        engine=rec.engine,
        bpm=rec.analysis.bpm,
        key=rec.analysis.key,
        key_confidence=rec.analysis.key_confidence,
        note_count=len(rec.raw_notes),
        waveform=rec.waveform,
        audio_url=base_audio_url,
        active_audio_url=active_audio_url,
        stem_separation_used=rec.stem_separation_used,
        active_stem=rec.active_stem,  # type: ignore[arg-type]
        available_stems=rec.available_stems,
        arrangement=rec.arrangement,
    )


@app.get("/", response_class=HTMLResponse)
def serve_index() -> HTMLResponse:
    index_path = FRONTEND_DIR / "index.html"
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "engines": {
            "ai_basic_pitch": ai_transcriber.is_available(),
            "dsp_librosa": True,
            "hybrid": ai_transcriber.is_available(),
            "stem_separator_demucs": stem_separator.is_available(),
        },
        "demucs_model": stem_separator.MODEL_NAME,
        "demucs_backend": getattr(stem_separator, "backend_type", "local"),
        "torch_device": stem_separator.get_device(),
        "instruments": list(INSTRUMENTS.keys()),
    }


@app.get("/api/instruments")
def list_instruments() -> list[dict]:
    out = []
    for spec in INSTRUMENTS.values():
        out.append(
            {
                "id": spec.id,
                "name": spec.name,
                "short_name": spec.short_name,
                "subtitle": spec.subtitle,
                "num_strings": spec.num_strings,
                "max_fret": spec.max_fret,
                "supports_capo": spec.supports_capo,
                "is_fretted": spec.is_fretted,
                "default_tuning": spec.default_tuning,
                "default_polyphony": spec.default_polyphony,
                "tunings": [
                    {
                        "id": t.id,
                        "name": t.name,
                        "string_names": t.string_names,
                        "open_midis": t.open_midis,
                    }
                    for t in spec.tunings.values()
                ],
            }
        )
    return out


@app.get("/api/demos", response_model=list[DemoTrackInfo])
def list_demos() -> list[DemoTrackInfo]:
    return _get_demos()


@app.get("/api/demos/{demo_id}/audio")
def get_demo_audio(demo_id: str) -> FileResponse:
    demos = {d.id: d for d in _get_demos()}
    if demo_id not in demos:
        raise HTTPException(status_code=404, detail="示例曲目不存在")
    wav_path = DEMOS_DIR / f"{demo_id}.wav"
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="示例音频文件未就绪")
    return FileResponse(str(wav_path), media_type="audio/wav", filename=f"{demo_id}.wav")


def _run_transcription_pipeline(
    source_path: Path,
    title: str,
    job_id: str,
    engine: str,
    instrument: str,
    tuning: str,
    mode: str,
    capo: int,
    transpose: int,
    quantize: str,
    sensitivity: float,
    max_polyphony: int,
    trim_start: float,
    trim_end: Optional[float],
    separate_stems: bool = False,
    target_stem: str = "guitar",
) -> JobRecord:
    sr_44k = 44100
    sr_22k = 22050
    stereo_44k, sr_44k, full_duration = decode_audio_stereo(
        source_path,
        target_sr=sr_44k,
        start_sec=trim_start,
        end_sec=trim_end,
    )
    trimmed_duration = float(stereo_44k.shape[1]) / float(sr_44k)
    actual_trim_start = max(0.0, trim_start)
    actual_trim_end = min(full_duration, trim_end) if trim_end is not None else full_duration
    if actual_trim_end <= actual_trim_start + 0.15:
        actual_trim_start = 0.0
        actual_trim_end = full_duration

    job_dir = store.job_dir(job_id)
    stereo_wav = job_dir / "stereo_44k.wav"
    save_wav(stereo_44k, sr_44k, stereo_wav)

    stereo_22k = _resample_stereo(stereo_44k, sr_44k, sr_22k)
    playable_wav = job_dir / "audio.wav"
    save_wav(stereo_22k, sr_22k, playable_wav)
    mono_full_22k = (0.5 * (stereo_22k[0] + stereo_22k[1])).astype(np.float32, copy=False)

    eff_engine = _resolve_eff_engine(engine)
    stem_separation_used = False
    stems_dir: Optional[Path] = None
    available_stems: list[StemInfo] = []
    active_stem = "full"
    stem_caches: dict[str, StemTranscriptionCache] = {}

    if separate_stems and stem_separator.is_available():
        stems_dir = job_dir / "stems"
        stem_meta = stem_separator.separate_to_dir(
            stereo_audio=stereo_44k,
            sr=sr_44k,
            out_dir=stems_dir,
            shifts=0,
            out_sr=sr_22k,
        )
        available_stems = [
            StemInfo(
                id=s["id"],
                label=s["label"],
                short_label=s["short_label"],
                description=s["description"],
                energy_ratio=s["energy_ratio"],
                transcribable=s["transcribable"],
                audio_url=f"/api/jobs/{job_id}/stems/{s['id']}",
            )
            for s in stem_meta
        ]
        stem_separation_used = True
        active_stem = target_stem if target_stem in TRANSCRIBABLE_STEMS else "guitar"

        # Music theory analysis (BPM, beats, key, chords) runs best on clean accompaniment
        acc_path = stems_dir / "accompaniment.wav"
        analysis_audio = mono_full_22k
        if acc_path.exists():
            acc_mono, _, _ = decode_audio_file(acc_path, target_sr=sr_22k)
            if float(np.sqrt(np.mean(acc_mono * acc_mono))) >= 1e-4:
                analysis_audio = acc_mono
        analysis = analyze_music(analysis_audio, sr=sr_22k)
        analysis.y_harm = None

        if active_stem == "full":
            stem_audio_22k = mono_full_22k
        else:
            stem_wav = stems_dir / f"{active_stem}.wav"
            stem_audio_22k, _, _ = decode_audio_file(stem_wav, target_sr=sr_22k)

        cache = _transcribe_mono_audio(stem_audio_22k, sr_22k, eff_engine, sensitivity, y_harm=None)
        stem_caches[active_stem] = cache
    else:
        analysis = analyze_music(mono_full_22k, sr=sr_22k)
        cache = _transcribe_mono_audio(
            mono_full_22k,
            sr_22k,
            eff_engine,
            sensitivity,
            y_harm=analysis.y_harm,
        )
        analysis.y_harm = None
        stem_caches["full"] = cache

    arrangement = build_arrangement(
        raw_notes=cache.raw_notes,
        analysis=analysis,
        instrument=instrument,
        tuning=tuning,
        mode=mode,
        capo=capo,
        transpose=transpose,
        quantize=quantize,
        sensitivity=sensitivity,
        max_polyphony=max_polyphony,
    )
    arrangement.ascii_tab = format_ascii_tab(arrangement, title=title)

    return JobRecord(
        job_id=job_id,
        title=title,
        audio_path=playable_wav,
        duration=round(trimmed_duration, 3),
        trim_start=round(actual_trim_start, 2),
        trim_end=round(actual_trim_end, 2),
        engine=eff_engine,  # type: ignore[arg-type]
        waveform=cache.waveform,
        analysis=analysis,
        raw_notes=cache.raw_notes,
        arrangement=arrangement,
        ai_frames=cache.ai_frames,
        ai_onsets=cache.ai_onsets,
        dsp_notes=cache.dsp_notes,
        stereo_audio_path=stereo_wav,
        stems_dir=stems_dir,
        stem_separation_used=stem_separation_used,
        active_stem=active_stem,
        available_stems=available_stems,
        stem_caches=stem_caches,
    )


@app.post("/api/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(
    file: Optional[UploadFile] = File(default=None),
    demo_id: Optional[str] = Form(default=None),
    engine: str = Form(default="ai"),
    instrument: str = Form(default="guitar"),
    tuning: str = Form(default="standard"),
    mode: str = Form(default="fingerstyle"),
    capo: int = Form(default=0),
    transpose: int = Form(default=0),
    quantize: str = Form(default="1/8"),
    sensitivity: float = Form(default=0.5),
    max_polyphony: int = Form(default=4),
    trim_start: float = Form(default=0.0),
    trim_end: Optional[float] = Form(default=None),
    separate_stems: bool = Form(default=False),
    target_stem: str = Form(default="guitar"),
) -> TranscribeResponse:
    if engine not in ("ai", "dsp", "hybrid"):
        engine = "ai"
    if instrument not in INSTRUMENTS:
        instrument = "guitar"
    if mode not in ("fingerstyle", "chords", "melody"):
        mode = "fingerstyle"
    if quantize not in ("1/8", "1/16"):
        quantize = "1/8"
    if target_stem not in TRANSCRIBABLE_STEMS:
        target_stem = "guitar"

    job_id = store.new_job_id()
    job_dir = store.job_dir(job_id)

    if file is not None and file.filename:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="上传的文件为空，请重新选择音频文件")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="音频文件不能超过 50 MB")
        safe_name = Path(file.filename).name
        src_path = job_dir / f"upload_{safe_name}"
        src_path.write_bytes(raw_bytes)
        title = Path(safe_name).stem or "未命名曲目"
    elif demo_id:
        demos = {d.id: d for d in _get_demos()}
        if demo_id not in demos:
            raise HTTPException(status_code=404, detail="指定的示例曲目不存在")
        src_path = DEMOS_DIR / f"{demo_id}.wav"
        title = demos[demo_id].title
    else:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="请上传音频文件或选择一个内置示例曲目")

    try:
        record = await asyncio.to_thread(
            _run_transcription_pipeline,
            src_path,
            title,
            job_id,
            engine,
            instrument,
            tuning,
            mode,
            max(0, min(10, capo)),
            max(-12, min(12, transpose)),
            quantize,
            max(0.05, min(0.95, sensitivity)),
            max(1, min(6, max_polyphony)),
            max(0.0, trim_start),
            trim_end,
            separate_stems,
            target_stem,
        )
    except ValueError as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"音频解析失败：{exc}") from exc

    store.put(record)
    return _build_transcribe_response(record)


@app.get("/api/jobs/{job_id}/audio")
def get_job_audio(job_id: str) -> FileResponse:
    rec = store.get(job_id)
    if rec is None or not rec.audio_path.exists():
        raise HTTPException(status_code=404, detail="音频任务不存在或已过期")
    return FileResponse(str(rec.audio_path), media_type="audio/wav", filename=f"{job_id}.wav")


@app.get("/api/jobs/{job_id}/stems/{stem_name}")
def get_job_stem_audio(job_id: str, stem_name: str) -> FileResponse:
    if stem_name not in VALID_STEM_FILES:
        raise HTTPException(status_code=404, detail="不支持的音轨类型")
    rec = store.get(job_id)
    if rec is None or rec.stems_dir is None:
        raise HTTPException(status_code=404, detail="该任务尚未执行 AI 分轨")
    stem_wav = rec.stems_dir / f"{stem_name}.wav"
    if not stem_wav.exists():
        raise HTTPException(status_code=404, detail="未找到对应的分轨音频文件")
    return FileResponse(str(stem_wav), media_type="audio/wav", filename=f"{job_id}_{stem_name}.wav")


def _switch_job_stem_sync(rec: JobRecord, req: SwitchStemRequest) -> None:
    sr_22k = 22050
    stem_id = req.stem

    # 1. Lazily run Demucs separation once if requested on a non-separated job
    if stem_id != "full" and not rec.stem_separation_used:
        src_for_sep = rec.stereo_audio_path if (rec.stereo_audio_path and rec.stereo_audio_path.exists()) else rec.audio_path
        stereo_44k, sr_44k, _ = decode_audio_stereo(src_for_sep, target_sr=44100)
        stems_dir = store.job_dir(rec.job_id) / "stems"
        stem_meta = stem_separator.separate_to_dir(
            stereo_audio=stereo_44k,
            sr=sr_44k,
            out_dir=stems_dir,
            shifts=0,
            out_sr=sr_22k,
        )
        rec.stems_dir = stems_dir
        rec.stem_separation_used = True
        rec.available_stems = [
            StemInfo(
                id=s["id"],
                label=s["label"],
                short_label=s["short_label"],
                description=s["description"],
                energy_ratio=s["energy_ratio"],
                transcribable=s["transcribable"],
                audio_url=f"/api/jobs/{rec.job_id}/stems/{s['id']}",
            )
            for s in stem_meta
        ]
        # Upgrade musical analysis (key/beats/chords) using drum-free accompaniment
        acc_path = stems_dir / "accompaniment.wav"
        if acc_path.exists():
            acc_mono, _, _ = decode_audio_file(acc_path, target_sr=sr_22k)
            if float(np.sqrt(np.mean(acc_mono * acc_mono))) >= 1e-4:
                new_analysis = analyze_music(acc_mono, sr=sr_22k)
                new_analysis.y_harm = None
                rec.analysis = new_analysis

    # 2. Transcribe this stem if not yet cached
    eff_sens = req.sensitivity if req.sensitivity is not None else 0.5
    if stem_id not in rec.stem_caches:
        if stem_id == "full":
            stem_mono, _, _ = decode_audio_file(rec.audio_path, target_sr=sr_22k)
        else:
            if rec.stems_dir is None:
                raise RuntimeError("分轨目录不存在")
            stem_wav = rec.stems_dir / f"{stem_id}.wav"
            stem_mono, _, _ = decode_audio_file(stem_wav, target_sr=sr_22k)
        rec.stem_caches[stem_id] = _transcribe_mono_audio(
            stem_mono,
            sr_22k,
            rec.engine,
            eff_sens,
            y_harm=None,
        )

    _apply_stem_cache_to_record(rec, stem_id)

    # 3. Dynamically re-decode cached activations if sensitivity differs
    notes_for_arrange = rec.raw_notes
    if rec.engine == "ai" and rec.ai_frames is not None and rec.ai_onsets is not None:
        notes_for_arrange = ai_transcriber.decode_activations(
            rec.ai_frames, rec.ai_onsets, sensitivity=eff_sens
        )
    elif rec.engine == "hybrid" and rec.ai_frames is not None and rec.ai_onsets is not None:
        ai_notes = ai_transcriber.decode_activations(
            rec.ai_frames, rec.ai_onsets, sensitivity=eff_sens
        )
        notes_for_arrange = merge_hybrid_notes(ai_notes, rec.dsp_notes or [])

    cur = rec.arrangement
    inst = req.instrument or cur.instrument
    tuning = req.tuning or cur.tuning
    if inst not in INSTRUMENTS:
        inst = "guitar"
    if tuning not in INSTRUMENTS[inst].tunings:
        tuning = INSTRUMENTS[inst].default_tuning

    mode = req.mode or cur.mode
    capo = req.capo if req.capo is not None else cur.capo
    transpose = req.transpose if req.transpose is not None else cur.transpose
    quantize = req.quantize or cur.quantize
    max_polyphony = req.max_polyphony if req.max_polyphony is not None else INSTRUMENTS[inst].default_polyphony

    arrangement = build_arrangement(
        raw_notes=notes_for_arrange,
        analysis=rec.analysis,
        instrument=inst,
        tuning=tuning,
        mode=mode,
        capo=capo,
        transpose=transpose,
        quantize=quantize,
        sensitivity=eff_sens,
        max_polyphony=max_polyphony,
    )
    arrangement.ascii_tab = format_ascii_tab(arrangement, title=rec.title)
    rec.arrangement = arrangement


@app.post("/api/jobs/{job_id}/stem", response_model=TranscribeResponse)
async def switch_job_stem(job_id: str, req: SwitchStemRequest) -> TranscribeResponse:
    rec = store.get(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="未找到对应的扒谱任务，请重新解析")
    if req.stem == "drums":
        raise HTTPException(
            status_code=400,
            detail="鼓组为无固定音高打击乐，暂不支持转为旋律/指弹乐谱，请选择吉他、人声、贝斯、钢琴或纯伴奏",
        )
    if req.stem != "full" and not rec.stem_separation_used and not stem_separator.is_available():
        raise HTTPException(status_code=503, detail="当前环境未安装 Demucs，无法执行 AI 6轨分轨")

    try:
        await asyncio.to_thread(_switch_job_stem_sync, rec, req)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"切换音轨失败：{exc}") from exc

    return _build_transcribe_response(rec)


@app.post("/api/jobs/{job_id}/arrange", response_model=ArrangementResult)
def rearrange_job(job_id: str, req: ArrangeRequest) -> ArrangementResult:
    rec = store.get(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="未找到对应的扒谱任务，请重新解析")

    notes_for_arrange = rec.raw_notes
    if rec.engine == "ai" and rec.ai_frames is not None and rec.ai_onsets is not None:
        notes_for_arrange = ai_transcriber.decode_activations(
            rec.ai_frames, rec.ai_onsets, sensitivity=req.sensitivity
        )
    elif rec.engine == "hybrid" and rec.ai_frames is not None and rec.ai_onsets is not None:
        ai_notes = ai_transcriber.decode_activations(
            rec.ai_frames, rec.ai_onsets, sensitivity=req.sensitivity
        )
        notes_for_arrange = merge_hybrid_notes(ai_notes, rec.dsp_notes or [])
    elif rec.dsp_notes is not None:
        notes_for_arrange = rec.dsp_notes

    arrangement = build_arrangement(
        raw_notes=notes_for_arrange,
        analysis=rec.analysis,
        instrument=req.instrument,
        tuning=req.tuning,
        mode=req.mode,
        capo=req.capo,
        transpose=req.transpose,
        quantize=req.quantize,
        sensitivity=req.sensitivity,
        max_polyphony=req.max_polyphony,
    )
    arrangement.ascii_tab = format_ascii_tab(arrangement, title=rec.title)
    rec.arrangement = arrangement
    return arrangement


@app.patch("/api/jobs/{job_id}/note", response_model=ArrangementResult)
def patch_note(job_id: str, req: NotePatchRequest) -> ArrangementResult:
    try:
        return store.patch_note(job_id, req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}/export/{fmt}")
def export_score(job_id: str, fmt: str) -> Response:
    rec = store.get(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="未找到对应的扒谱任务")

    safe_base = "".join(c if c.isalnum() or c in ("-", "_", " ") else "_" for c in rec.title).strip() or "tabcraft"
    inst = rec.arrangement.instrument
    filename_base = f"{safe_base}_{inst}"

    if fmt == "txt":
        text = format_ascii_tab(rec.arrangement, title=rec.title)
        encoded_name = quote(f"{filename_base}.txt")
        return Response(
            content=text.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded_name}"},
        )
    if fmt == "mid":
        midi_bytes = export_midi(rec.arrangement)
        encoded_name = quote(f"{filename_base}.mid")
        return Response(
            content=midi_bytes,
            media_type="audio/midi",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded_name}"},
        )
    if fmt == "musicxml":
        xml_text = export_musicxml(rec.arrangement, title=rec.title)
        encoded_name = quote(f"{filename_base}.musicxml")
        return Response(
            content=xml_text.encode("utf-8"),
            media_type="application/vnd.recordare.musicxml+xml; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded_name}"},
        )

    raise HTTPException(status_code=400, detail=f"不支持的导出格式：{fmt}")
