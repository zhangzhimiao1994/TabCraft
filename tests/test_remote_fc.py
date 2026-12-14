from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.audio_io import decode_audio_file, decode_audio_stereo, ensure_demo_tracks
import backend.main as backend_main
from backend.stem_separator import (
    STEM_ORDER,
    DemucsStemSeparator,
    DisabledStemSeparator,
    RemoteDemucsStemSeparator,
    create_stem_separator,
)
from backend.transcriber_ai import BasicPitchONNXTranscriber


def _load_fc_app():
    fc_path = ROOT_DIR / "deploy" / "aliyun_fc_gpu" / "fc_app.py"
    spec = importlib.util.spec_from_file_location("tabcraft_fc_app", str(fc_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fc_worker_auth_and_health(monkeypatch: pytest.MonkeyPatch) -> None:
    fc_mod = _load_fc_app()
    monkeypatch.setenv("DEMUCS_API_TOKEN", "fc-secret-token")

    with TestClient(fc_mod.app) as fc_client:
        h = fc_client.get("/health")
        assert h.status_code == 200
        assert h.json()["model"] == "htdemucs_6s"

        init_res = fc_client.post("/initialize")
        assert init_res.status_code == 200
        assert init_res.json()["status"] == "initialized"

        # Missing Bearer token -> 401
        r_no_auth = fc_client.post(
            "/separate",
            files={"file": ("tiny.ogg", b"dummy", "audio/ogg")},
        )
        assert r_no_auth.status_code == 401

        # Wrong Bearer token -> 401
        r_bad_auth = fc_client.post(
            "/separate",
            headers={"Authorization": "Bearer wrong-token"},
            files={"file": ("tiny.ogg", b"dummy", "audio/ogg")},
        )
        assert r_bad_auth.status_code == 401


def test_remote_demucs_separator_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fc_mod = _load_fc_app()
    token = "fc-e2e-token-123"
    monkeypatch.setenv("DEMUCS_API_TOKEN", token)

    ensure_demo_tracks(backend_main.DEMOS_DIR)
    stereo, sr, _ = decode_audio_stereo(
        backend_main.DEMOS_DIR / "pop_band_mix.wav",
        target_sr=44100,
        start_sec=0.0,
        end_sec=4.0,
    )

    remote_sep = RemoteDemucsStemSeparator(
        remote_url="http://testserver",
        token=token,
        timeout_sec=120.0,
        audio_format="ogg",
        fallback_local=False,
        client_factory=lambda: TestClient(fc_mod.app),
    )
    assert remote_sep.is_available() is True
    assert remote_sep.get_device() == "remote-gpu"

    out_dir = tmp_path / "remote_stems"
    stems = remote_sep.separate_to_dir(stereo, sr=sr, out_dir=out_dir, shifts=0, out_sr=22050)
    assert [s["id"] for s in stems] == STEM_ORDER
    for s in stems:
        wav_path = Path(s["file_path"])
        assert wav_path.exists() and wav_path.stat().st_size > 1000
        assert 0.0 <= s["energy_ratio"] <= 1.0

    # Verify separated guitar stem is decodable and produces real notes in Basic Pitch
    guitar_mono, g_sr, _ = decode_audio_file(out_dir / "guitar.wav", target_sr=22050)
    bp = BasicPitchONNXTranscriber()
    assert bp.is_available()
    notes = bp.transcribe(guitar_mono, sr=g_sr, sensitivity=0.5)
    assert len(notes) > 0, "Expected Basic Pitch notes from remotely separated guitar stem"


def test_create_stem_separator_modes_and_health(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEMUCS_REMOTE_URL", raising=False)

    monkeypatch.setenv("DEMUCS_MODE", "disabled")
    s_dis = create_stem_separator()
    assert isinstance(s_dis, DisabledStemSeparator)
    assert s_dis.is_available() is False
    assert s_dis.get_device() == "disabled"

    monkeypatch.setenv("DEMUCS_MODE", "local")
    s_loc = create_stem_separator()
    assert isinstance(s_loc, DemucsStemSeparator)
    assert s_loc.backend_type == "local"

    monkeypatch.setenv("DEMUCS_MODE", "auto")
    s_auto_local = create_stem_separator()
    assert isinstance(s_auto_local, DemucsStemSeparator)

    monkeypatch.setenv("DEMUCS_REMOTE_URL", "https://fc-demucs.example.fcapp.run/")
    s_auto_remote = create_stem_separator()
    assert isinstance(s_auto_remote, RemoteDemucsStemSeparator)
    assert s_auto_remote.remote_url == "https://fc-demucs.example.fcapp.run"
    assert s_auto_remote.get_device() == "remote-gpu"

    monkeypatch.setenv("DEMUCS_MODE", "remote")
    monkeypatch.setattr(backend_main, "stem_separator", s_auto_remote)
    with TestClient(backend_main.app) as client:
        h = client.get("/api/health").json()
        assert h["engines"]["stem_separator_demucs"] is True
        assert h["demucs_backend"] == "remote"
        assert h["torch_device"] == "remote-gpu"
