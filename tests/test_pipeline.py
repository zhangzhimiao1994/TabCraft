from __future__ import annotations

import io
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import av
from fastapi.testclient import TestClient
import mido
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.arranger import build_arrangement, recommend_capo
from backend.audio_io import _render_sequence, decode_audio_file, save_wav
from backend.exporters import export_midi, export_musicxml, format_ascii_tab
from backend.instruments import INSTRUMENTS
from backend.main import app
from backend.models import NoteEvent
from backend.music_analysis import MusicAnalysis, RawChordSegment, analyze_music
from backend.transcriber_ai import BasicPitchONNXTranscriber
from backend.transcriber_dsp import DSPTranscriber


def _make_c_major_melody_wav(path: Path) -> Path:
    # C4(60), E4(64), G4(67), C5(72) at 120 BPM (0.5s per beat)
    events = [
        (0.0, 0.45, 60, 0.85),
        (0.5, 0.45, 64, 0.85),
        (1.0, 0.45, 67, 0.85),
        (1.5, 0.70, 72, 0.85),
    ]
    audio = _render_sequence(events, total_sec=2.5, sr=44100, brightness=0.52, seed=7)
    save_wav(audio, 44100, path)
    return path


def test_pyav_decode_wav_and_ogg_roundtrip(tmp_path: Path) -> None:
    wav_path = _make_c_major_melody_wav(tmp_path / "melody.wav")
    y, sr, dur = decode_audio_file(wav_path, target_sr=22050)
    assert sr == 22050
    assert dur > 2.4
    assert y.dtype == np.float32
    assert np.max(np.abs(y)) > 0.1

    # Encode OGG Vorbis or MP3/FLAC via PyAV and decode back (no system ffmpeg binary)
    flac_path = tmp_path / "melody.flac"
    with av.open(str(flac_path), mode="w") as container:
        stream = container.add_stream("flac", rate=22050)
        stream.layout = "mono"
        pcm = (np.clip(y, -1.0, 1.0) * 32767).astype(np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
        frame.sample_rate = 22050
        for pkt in stream.encode(frame):
            container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)

    y2, sr2, dur2 = decode_audio_file(flac_path, target_sr=22050, start_sec=0.2, end_sec=1.8)
    assert sr2 == 22050
    assert 1.5 <= len(y2) / sr2 <= 1.7
    assert dur2 > 2.4


def test_ai_basic_pitch_onnx_accuracy(tmp_path: Path) -> None:
    transcriber = BasicPitchONNXTranscriber()
    assert transcriber.is_available(), "Basic Pitch ONNX model should be available"

    wav_path = _make_c_major_melody_wav(tmp_path / "c_major.wav")
    y, sr, _ = decode_audio_file(wav_path, target_sr=22050)
    notes = transcriber.transcribe(y, sr=sr, sensitivity=0.55)
    detected_midis = {n.midi for n in notes}
    expected = {60, 64, 67, 72}
    assert expected.issubset(detected_midis), f"Expected {expected}, got {detected_midis}"


def test_dsp_transcriber_and_music_analysis(tmp_path: Path) -> None:
    wav_path = _make_c_major_melody_wav(tmp_path / "c_major_dsp.wav")
    y, sr, _ = decode_audio_file(wav_path, target_sr=22050)

    analysis = analyze_music(y, sr=sr)
    assert 60.0 <= analysis.bpm <= 190.0
    assert "C" in analysis.key or "A Minor" in analysis.key

    dsp = DSPTranscriber()
    notes = dsp.transcribe(y, sr=sr, sensitivity=0.55, y_harm=analysis.y_harm)
    detected_midis = {n.midi for n in notes}
    hits = {60, 64, 67, 72} & detected_midis
    assert len(hits) >= 3, f"DSP should detect >=3 notes of C-major arpeggio, got {detected_midis}"


def test_viterbi_fretboard_and_ukulele_high_g_invariants() -> None:
    analysis = MusicAnalysis(
        bpm=100.0,
        beat_times=[i * 0.6 for i in range(17)],
        measure_starts=[i * 2.4 for i in range(4)],
        key="C Major",
        key_confidence=0.9,
        chords=[RawChordSegment(measure=0, beat=1.0, time=0.0, chord="C", root="C", quality="")],
        duration=9.6,
    )
    # Include G4 (67), C4 (60), E4 (64), A4 (69) - the exact open strings of High-G Ukulele!
    raw_notes = [
        NoteEvent(start_time=0.0, end_time=0.5, midi=67, confidence=0.9),
        NoteEvent(start_time=0.6, end_time=1.1, midi=60, confidence=0.9),
        NoteEvent(start_time=1.2, end_time=1.7, midi=64, confidence=0.9),
        NoteEvent(start_time=1.8, end_time=2.3, midi=69, confidence=0.9),
        # Also a simultaneous C major chord
        NoteEvent(start_time=2.4, end_time=3.2, midi=60, confidence=0.85),
        NoteEvent(start_time=2.4, end_time=3.2, midi=64, confidence=0.85),
        NoteEvent(start_time=2.4, end_time=3.2, midi=67, confidence=0.85),
        NoteEvent(start_time=2.4, end_time=3.2, midi=72, confidence=0.90),
    ]

    # Ukulele High-G check
    uke_arr = build_arrangement(raw_notes, analysis, instrument="ukulele", tuning="high_g", mode="fingerstyle")
    assert uke_arr.string_open_midis == [69, 64, 60, 67]
    for m in uke_arr.measures:
        by_step = {}
        for ev in m.events:
            assert 0 <= ev.string < 4
            assert 0 <= ev.fret <= INSTRUMENTS["ukulele"].max_fret
            assert ev.midi == uke_arr.string_open_midis[ev.string] + ev.fret
            by_step.setdefault(ev.step, []).append(ev)
        for evs in by_step.values():
            strings = [e.string for e in evs]
            assert len(strings) == len(set(strings)), "Same string played twice simultaneously!"
            nonzero = [e.fret for e in evs if e.fret > 0]
            if len(nonzero) >= 2:
                assert max(nonzero) - min(nonzero) <= 4

    # Verify G4 (67) on High-G picks open 4th string (string=3, fret=0)
    first_note = uke_arr.measures[0].events[0]
    assert first_note.midi == 67 and first_note.string == 3 and first_note.fret == 0

    # Guitar Standard & Drop D check
    for tuning in ("standard", "drop_d"):
        gtr_arr = build_arrangement(raw_notes, analysis, instrument="guitar", tuning=tuning, capo=2)
        for m in gtr_arr.measures:
            for ev in m.events:
                assert 0 <= ev.string < 6
                assert 0 <= ev.fret <= INSTRUMENTS["guitar"].max_fret
                assert ev.midi == gtr_arr.string_open_midis[ev.string] + ev.fret

    # Bass, Kalimba, Jianpu, and silent-audio robustness
    for inst in ("bass", "kalimba", "jianpu"):
        arr_ok = build_arrangement(raw_notes, analysis, instrument=inst)
        assert len(arr_ok.measures) >= 1
        arr_empty = build_arrangement([], analysis, instrument=inst)
        assert len(arr_empty.measures) >= 1


def test_smart_capo_advisor_d_major() -> None:
    guitar_open = INSTRUMENTS["guitar"].tunings["standard"].open_midis
    # D - Bm - G - A -> with Capo 2 becomes C - Am - F - G (or D-A-Bm-G -> C-G-Am-F)!
    # Even better: D - A - Bm - G -> at Capo 2: C - G - Am - F (3/4 open easy!) vs Capo 0 (D, A, G, Bm -> Bm is barre)
    # Use D - F#m - Bm - G - A -> at Capo 2: C - Em - Am - F - G (4/5 super easy open shapes vs 2 barre chords at Capo 0!)
    chords = ["D", "F#m", "Bm", "G", "A", "D", "F#m", "Bm"]
    notes = [NoteEvent(start_time=i * 0.5, end_time=i * 0.5 + 0.4, midi=m, confidence=0.8) for i, m in enumerate([62, 66, 69, 71, 74])]
    capo, reason = recommend_capo("guitar", chords, notes, guitar_open, 15)
    assert capo == 2, f"Expected Capo 2 for D-F#m-Bm-G-A, got Capo {capo} ({reason})"


def test_exporters_ascii_midi_musicxml() -> None:
    analysis = MusicAnalysis(
        bpm=110.0,
        beat_times=[i * (60.0 / 110.0) for i in range(9)],
        measure_starts=[0.0, 2.1818],
        key="C Major",
        key_confidence=0.95,
        chords=[
            RawChordSegment(measure=0, beat=1.0, time=0.0, chord="C", root="C", quality=""),
            RawChordSegment(measure=1, beat=1.0, time=2.1818, chord="G", root="G", quality=""),
        ],
        duration=4.36,
    )
    notes = [
        NoteEvent(start_time=0.0, end_time=0.5, midi=60, confidence=0.9),
        NoteEvent(start_time=0.55, end_time=1.0, midi=64, confidence=0.9),
        NoteEvent(start_time=1.1, end_time=1.6, midi=67, confidence=0.9),
        NoteEvent(start_time=2.2, end_time=2.8, midi=67, confidence=0.9),
    ]
    arr = build_arrangement(notes, analysis, instrument="guitar", tuning="standard", capo=0)

    ascii_out = format_ascii_tab(arr, title="Test Song")
    assert "e |" in ascii_out and "E |" in ascii_out and "Test Song" in ascii_out

    midi_bytes = export_midi(arr)
    mid = mido.MidiFile(file=io.BytesIO(midi_bytes))
    note_ons = [msg for tr in mid.tracks for msg in tr if msg.type == "note_on" and msg.velocity > 0]
    assert len(note_ons) >= 4

    xml_str = export_musicxml(arr, title="Test Song")
    root = ET.fromstring(xml_str)
    assert root.tag == "score-partwise"
    tech_strings = root.findall(".//technical/string")
    tech_frets = root.findall(".//technical/fret")
    assert len(tech_strings) >= 4 and len(tech_frets) >= 4

    # Verify every measure sums strictly to 16 divisions (4/4 with divisions=4)
    for measure in root.findall(".//part/measure"):
        total_divs = 0
        for note in measure.findall("note"):
            if note.find("chord") is not None:
                continue
            total_divs += int(note.findtext("duration"))
        assert total_divs == 16, f"Measure {measure.attrib['number']} duration={total_divs}, expected 16"


def test_fastapi_integration_end_to_end(tmp_path: Path) -> None:
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        demos = client.get("/api/demos").json()
        assert len(demos) == 4
        assert any(d["id"] == "pop_band_mix" for d in demos)

        # 1. Transcribe built-in demo using AI engine
        tr = client.post(
            "/api/transcribe",
            data={"demo_id": "twinkle_fingerstyle", "engine": "ai", "instrument": "guitar"},
        )
        assert tr.status_code == 200, tr.text
        body = tr.json()
        job_id = body["job_id"]
        assert body["note_count"] > 0
        assert len(body["arrangement"]["measures"]) >= 1
        assert body["stem_separation_used"] is False
        assert body["active_stem"] == "full"

        # 2. Switch across all instruments and modes via /arrange
        for inst, tuning, mode in [
            ("ukulele", "high_g", "fingerstyle"),
            ("ukulele", "high_g", "chords"),
            ("bass", "standard", "fingerstyle"),
            ("kalimba", "c_major_17", "fingerstyle"),
            ("jianpu", "movable_do", "melody"),
            ("guitar", "standard", "fingerstyle"),
        ]:
            ar = client.post(
                f"/api/jobs/{job_id}/arrange",
                json={"instrument": inst, "tuning": tuning, "mode": mode, "capo": 0, "transpose": 0},
            )
            assert ar.status_code == 200, f"Arrange failed for {inst}: {ar.text}"
            assert ar.json()["instrument"] == inst

        # 3. Patch a note fingering & test export formats
        arr_guitar = client.post(
            f"/api/jobs/{job_id}/arrange",
            json={"instrument": "guitar", "tuning": "standard", "mode": "fingerstyle"},
        ).json()
        first_ev = next(ev for m in arr_guitar["measures"] for ev in m["events"])
        if first_ev["alternatives"]:
            alt = first_ev["alternatives"][-1]
            patched = client.patch(
                f"/api/jobs/{job_id}/note",
                json={"note_id": first_ev["id"], "string": alt["string"], "fret": alt["fret"]},
            )
            assert patched.status_code == 200

        for fmt in ("txt", "mid", "musicxml"):
            exp = client.get(f"/api/jobs/{job_id}/export/{fmt}")
            assert exp.status_code == 200
            assert len(exp.content) > 20

        # 4. Upload a real WAV file via multipart form
        wav_path = _make_c_major_melody_wav(tmp_path / "upload_test.wav")
        with wav_path.open("rb") as fh:
            up = client.post(
                "/api/transcribe",
                files={"file": ("upload_test.wav", fh, "audio/wav")},
                data={"engine": "dsp", "instrument": "ukulele", "tuning": "high_g"},
            )
        assert up.status_code == 200, up.text
        assert up.json()["arrangement"]["instrument"] == "ukulele"


def test_decode_audio_stereo() -> None:
    from backend.audio_io import decode_audio_stereo, ensure_demo_tracks
    from backend.main import DEMOS_DIR

    ensure_demo_tracks(DEMOS_DIR)
    pop_wav = DEMOS_DIR / "pop_band_mix.wav"
    assert pop_wav.exists()

    stereo, sr, full_dur = decode_audio_stereo(pop_wav, target_sr=44100, start_sec=0.0, end_sec=6.0)
    assert sr == 44100
    assert stereo.ndim == 2 and stereo.shape[0] == 2
    assert stereo.dtype == np.float32
    assert 5.8 <= stereo.shape[1] / sr <= 6.2
    assert full_dur > 15.0
    # Wide-panned guitar creates measurable L/R difference
    diff_rms = float(np.sqrt(np.mean((stereo[0] - stereo[1]) ** 2)))
    assert diff_rms > 0.01, f"Expected stereo L/R separation, got diff_rms={diff_rms}"


def test_demucs_6s_stem_separation(tmp_path: Path) -> None:
    from backend.audio_io import decode_audio_stereo, ensure_demo_tracks
    from backend.main import DEMOS_DIR
    from backend.stem_separator import STEM_ORDER, DemucsStemSeparator

    sep = DemucsStemSeparator()
    assert sep.is_available(), "Demucs should be installed"

    ensure_demo_tracks(DEMOS_DIR)
    stereo, sr, _ = decode_audio_stereo(DEMOS_DIR / "pop_band_mix.wav", target_sr=44100, start_sec=0.0, end_sec=6.0)

    out_dir = tmp_path / "stems"
    stems = sep.separate_to_dir(stereo, sr=sr, out_dir=out_dir, shifts=0, out_sr=22050)
    ids = [s["id"] for s in stems]
    assert ids == STEM_ORDER
    for s in stems:
        wav_file = Path(s["file_path"])
        assert wav_file.exists() and wav_file.stat().st_size > 1000
        assert 0.0 <= s["energy_ratio"] <= 1.0
    assert any(s["id"] == "drums" and s["transcribable"] is False for s in stems)
    assert any(s["id"] == "guitar" and s["transcribable"] is True for s in stems)


def test_fastapi_demucs_transcribe_and_stem_switch() -> None:
    import time

    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["engines"]["stem_separator_demucs"] is True
        assert health["demucs_model"] == "htdemucs_6s"

        # 1. Transcribe 6s clip of pop_band_mix with Demucs 6-stem separation
        tr = client.post(
            "/api/transcribe",
            data={
                "demo_id": "pop_band_mix",
                "engine": "ai",
                "instrument": "guitar",
                "tuning": "standard",
                "mode": "fingerstyle",
                "trim_start": "0",
                "trim_end": "6",
                "separate_stems": "true",
                "target_stem": "guitar",
            },
        )
        assert tr.status_code == 200, tr.text
        body = tr.json()
        job_id = body["job_id"]
        assert body["stem_separation_used"] is True
        assert body["active_stem"] == "guitar"
        assert len(body["available_stems"]) == 7
        assert body["note_count"] > 0
        assert body["active_audio_url"] == f"/api/jobs/{job_id}/stems/guitar"

        wav_res = client.get(body["active_audio_url"])
        assert wav_res.status_code == 200 and len(wav_res.content) > 1000

        # 2. Switch to vocals stem (Demucs already cached, only runs Basic Pitch on vocals)
        sw_voc = client.post(
            f"/api/jobs/{job_id}/stem",
            json={"stem": "vocals", "instrument": "jianpu", "mode": "melody"},
        )
        assert sw_voc.status_code == 200, sw_voc.text
        voc_body = sw_voc.json()
        assert voc_body["active_stem"] == "vocals"
        assert voc_body["arrangement"]["instrument"] == "jianpu"
        assert voc_body["note_count"] > 0
        voc_wav = client.get(voc_body["active_audio_url"])
        assert voc_wav.status_code == 200 and len(voc_wav.content) > 1000

        # 3. Switch back to guitar -> should hit transcription cache immediately (< 1s)
        t0 = time.time()
        sw_gtr = client.post(
            f"/api/jobs/{job_id}/stem",
            json={"stem": "guitar", "instrument": "guitar", "mode": "fingerstyle"},
        )
        elapsed = time.time() - t0
        assert sw_gtr.status_code == 200, sw_gtr.text
        assert sw_gtr.json()["active_stem"] == "guitar"
        assert elapsed < 2.0, f"Expected cached guitar switch < 2s, took {elapsed:.2f}s"

        # 4. Drums cannot be transcribed into pitched tab -> HTTP 400
        bad_drums = client.post(f"/api/jobs/{job_id}/stem", json={"stem": "drums"})
        assert bad_drums.status_code == 400
