from __future__ import annotations

import hmac
import io
import json
import os
import threading
import time
import zipfile
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
import numpy as np
import soundfile as sf
import soxr
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model


MODEL_NAME = "htdemucs_6s"
STEM_ORDER = ["guitar", "vocals", "bass", "piano", "accompaniment", "other", "drums"]
CORE_DEMUCS_STEMS = ("drums", "bass", "other", "vocals", "guitar", "piano")
HARMONIC_ACCOMP_STEMS = ("guitar", "piano", "bass", "other")

app = FastAPI(title="TabCraft Demucs GPU Worker (Aliyun FC 3.0)", version="1.0.0")

_model = None
_model_lock = threading.Lock()


def _detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _get_model():
    global _model
    with _model_lock:
        if _model is None:
            m = get_model(MODEL_NAME)
            m.eval()
            m.to(_detect_device())
            _model = m
        return _model


def _verify_bearer(request: Request) -> None:
    expected = os.environ.get("DEMUCS_API_TOKEN", "").strip()
    if not expected:
        return
    auth = request.headers.get("authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    provided = auth[len("Bearer ") :].strip()
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid Bearer token")


def _ensure_stereo_2_x_n(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.ndim == 2 and arr.shape[0] != 2 and arr.shape[1] == 2:
        arr = arr.T
    elif arr.ndim == 2 and arr.shape[0] == 1:
        arr = np.vstack([arr, arr])
    return np.nan_to_num(arr[:2], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def _resample_stereo(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    stereo = _ensure_stereo_2_x_n(audio)
    if orig_sr == target_sr:
        return stereo
    left = soxr.resample(stereo[0], orig_sr, target_sr)
    right = soxr.resample(stereo[1], orig_sr, target_sr)
    n = min(len(left), len(right))
    return np.stack([left[:n], right[:n]], axis=0).astype(np.float32, copy=False)


def _decode_bytes(raw_bytes: bytes, target_sr: int = 44100) -> tuple[np.ndarray, int]:
    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        return _ensure_stereo_2_x_n(data), int(sr)
    except Exception:
        import av

        chunks: list[np.ndarray] = []
        with av.open(io.BytesIO(raw_bytes)) as container:
            streams = [s for s in container.streams if s.type == "audio"]
            if not streams:
                raise HTTPException(status_code=400, detail="Audio stream not found")
            resampler = av.AudioResampler(format="fltp", layout="stereo", rate=target_sr)
            for frame in container.decode(streams[0]):
                for rf in resampler.resample(frame):
                    chunks.append(_ensure_stereo_2_x_n(rf.to_ndarray()))
            for rf in resampler.resample(None):
                chunks.append(_ensure_stereo_2_x_n(rf.to_ndarray()))
        if not chunks:
            raise HTTPException(status_code=400, detail="Empty audio payload")
        return np.concatenate(chunks, axis=1).astype(np.float32, copy=False), target_sr


def _encode_stem_bytes(stereo_2_x_n: np.ndarray, sr: int, stem_format: str) -> tuple[bytes, str]:
    data_n2 = stereo_2_x_n.T.astype(np.float32, copy=False)
    peak = float(np.max(np.abs(data_n2))) if data_n2.size else 0.0
    if peak > 0.99:
        data_n2 = data_n2 * (0.98 / peak)

    fmt = (stem_format or "ogg").lower().strip()
    buf = io.BytesIO()
    if fmt == "wav":
        sf.write(buf, data_n2, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue(), "wav"
    if fmt == "flac":
        sf.write(buf, data_n2, sr, format="FLAC", subtype="PCM_16")
        return buf.getvalue(), "flac"

    sf.write(buf, data_n2, sr, format="OGG")
    return buf.getvalue(), "ogg"


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": _detect_device(),
        "model_loaded": _model is not None,
    }


@app.post("/initialize")
def initialize() -> dict:
    t0 = time.time()
    _get_model()
    return {
        "status": "initialized",
        "model": MODEL_NAME,
        "device": _detect_device(),
        "elapsed_sec": round(time.time() - t0, 3),
    }


@app.post("/separate")
def separate_endpoint(
    request: Request,
    file: UploadFile = File(...),
    shifts: int = Form(default=0),
    out_sr: int = Form(default=22050),
    stem_format: str = Form(default="ogg"),
) -> Response:
    _verify_bearer(request)

    raw_bytes = file.file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio is empty")

    out_sr = max(16000, min(48000, int(out_sr)))
    shifts = max(0, min(4, int(shifts)))

    t0 = time.time()
    device = _detect_device()
    model = _get_model()
    model_sr = int(getattr(model, "samplerate", 44100))

    try:
        stereo, src_sr = _decode_bytes(raw_bytes, target_sr=model_sr)
        wav_44k = _resample_stereo(stereo, src_sr, model_sr)
        wav_tensor = torch.from_numpy(np.ascontiguousarray(wav_44k)).float().to(device)

        ref = wav_tensor.mean(0)
        ref_mean = ref.mean()
        ref_std = ref.std().clamp_min(1e-6)
        wav_norm = (wav_tensor - ref_mean) / ref_std

        with torch.no_grad():
            estimates = apply_model(
                model,
                wav_norm.unsqueeze(0),
                device=device,
                shifts=shifts,
                split=True,
                overlap=0.25,
                progress=False,
            )[0]

        estimates = (estimates * ref_std + ref_mean).detach().cpu().numpy().astype(np.float32)
        sources = list(model.sources)
        stems_map: dict[str, np.ndarray] = {
            name: estimates[idx] for idx, name in enumerate(sources)
        }

        acc_components = [stems_map[k] for k in HARMONIC_ACCOMP_STEMS if k in stems_map]
        stems_map["accompaniment"] = (
            np.sum(acc_components, axis=0).astype(np.float32) if acc_components else wav_44k.copy()
        )

        core_rms = {
            name: float(np.sqrt(np.mean(stems_map[name] ** 2))) if name in stems_map else 0.0
            for name in CORE_DEMUCS_STEMS
        }
        total_core_rms = sum(core_rms.values()) or 1.0
        core_ratios = {k: v / total_core_rms for k, v in core_rms.items()}

        zip_buf = io.BytesIO()
        manifest_stems: list[dict] = []
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_STORED) as zf:
            for stem_id in STEM_ORDER:
                arr = stems_map.get(stem_id)
                if arr is None:
                    continue
                res = _resample_stereo(arr, model_sr, out_sr)
                encoded_bytes, ext = _encode_stem_bytes(res, out_sr, stem_format)
                filename = f"{stem_id}.{ext}"
                zf.writestr(filename, encoded_bytes)

                if stem_id == "accompaniment":
                    ratio = min(1.0, sum(core_ratios.get(k, 0.0) for k in HARMONIC_ACCOMP_STEMS))
                else:
                    ratio = core_ratios.get(stem_id, 0.0)

                manifest_stems.append(
                    {
                        "id": stem_id,
                        "filename": filename,
                        "energy_ratio": round(float(ratio), 3),
                        "transcribable": stem_id != "drums",
                    }
                )

            manifest = {
                "model": MODEL_NAME,
                "device": device,
                "out_sr": out_sr,
                "stems": manifest_stems,
            }
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False).encode("utf-8"))

        elapsed = round(time.time() - t0, 3)
        return Response(
            content=zip_buf.getvalue(),
            media_type="application/zip",
            headers={
                "X-Demucs-Device": device,
                "X-Demucs-Elapsed-Sec": str(elapsed),
            },
        )
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
