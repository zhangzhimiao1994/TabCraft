from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import threading
import time
from typing import Callable, Optional
import zipfile

import httpx
import numpy as np
import soundfile as sf
import soxr

from backend.audio_io import save_wav


STEM_ORDER: list[str] = [
    "guitar",
    "vocals",
    "bass",
    "piano",
    "accompaniment",
    "other",
    "drums",
]

VALID_STEM_FILES: set[str] = set(STEM_ORDER)
CORE_DEMUCS_STEMS: tuple[str, ...] = ("drums", "bass", "other", "vocals", "guitar", "piano")
HARMONIC_ACCOMP_STEMS: tuple[str, ...] = ("guitar", "piano", "bass", "other")

STEM_SPECS: dict[str, dict] = {
    "guitar": {
        "label": "吉他",
        "short_label": "吉他",
        "description": "分离出的原声/电吉他轨，适合直接扒吉他六线谱",
        "transcribable": True,
    },
    "vocals": {
        "label": "人声主旋律",
        "short_label": "人声",
        "description": "人声主唱音轨，适合扒主旋律单音、简谱或卡林巴谱",
        "transcribable": True,
    },
    "bass": {
        "label": "贝斯",
        "short_label": "贝斯",
        "description": "低音贝斯声部，适合扒电贝斯四线谱与根音律动",
        "transcribable": True,
    },
    "piano": {
        "label": "钢琴 / 键盘",
        "short_label": "钢琴",
        "description": "分离出的钢琴/电钢和声轨",
        "transcribable": True,
    },
    "accompaniment": {
        "label": "纯伴奏 (去鼓/人声)",
        "short_label": "纯伴奏",
        "description": "合并吉他+钢琴+贝斯+其他乐器，彻底去除鼓声与人声干扰",
        "transcribable": True,
    },
    "other": {
        "label": "其他乐器",
        "short_label": "其他",
        "description": "弦乐、合成器、管乐或其他铺底乐器",
        "transcribable": True,
    },
    "drums": {
        "label": "鼓组 (打击乐)",
        "short_label": "鼓组",
        "description": "无固定音高打击乐轨道（已从伴奏中自动滤除）",
        "transcribable": False,
    },
    "full": {
        "label": "原曲完整混音",
        "short_label": "原曲",
        "description": "未分离的原始立体声混音",
        "transcribable": True,
    },
}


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


def _encode_stereo_bytes(
    stereo_audio: np.ndarray,
    sr: int,
    fmt: str = "ogg",
) -> tuple[bytes, str, str]:
    """Encode stereo (2, N) float32 array to compact compressed bytes for HTTP transport."""
    stereo = _ensure_stereo_2_x_n(stereo_audio)
    data_n2 = stereo.T  # soundfile expects (N, channels)
    peak = float(np.max(np.abs(data_n2))) if data_n2.size else 0.0
    if peak > 0.99:
        data_n2 = data_n2 * (0.98 / peak)

    norm_fmt = (fmt or "ogg").lower().strip()
    if norm_fmt not in ("ogg", "flac", "wav"):
        norm_fmt = "ogg"

    buf = io.BytesIO()
    if norm_fmt == "wav":
        sf.write(buf, data_n2, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue(), "input.wav", "audio/wav"
    if norm_fmt == "flac":
        sf.write(buf, data_n2, sr, format="FLAC", subtype="PCM_16")
        return buf.getvalue(), "input.flac", "audio/flac"

    sf.write(buf, data_n2, sr, format="OGG")
    return buf.getvalue(), "input.ogg", "audio/ogg"


class DemucsStemSeparator:
    """Singleton wrapper around Meta Demucs v4 (htdemucs_6s) 6-stem AI separation."""

    MODEL_NAME = "htdemucs_6s"
    backend_type = "local"

    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()

    def is_available(self) -> bool:
        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("demucs") is not None
        )

    def get_device(self) -> str:
        if importlib.util.find_spec("torch") is None:
            return "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    def _load_model(self):
        with self._lock:
            if self._model is None:
                from demucs.pretrained import get_model

                model = get_model(self.MODEL_NAME)
                model.eval()
                model.to(self.get_device())
                self._model = model
            return self._model

    def separate_to_dir(
        self,
        stereo_audio: np.ndarray,
        sr: int,
        out_dir: str | Path,
        shifts: int = 0,
        out_sr: int = 22050,
    ) -> list[dict]:
        """
        Separate stereo audio into 6 Demucs stems + composite harmonic accompaniment.
        Saves compact 22.05 kHz stereo WAV files into out_dir and returns ordered stem metadata.
        """
        if not self.is_available():
            raise RuntimeError("Demucs 未安装，无法执行 AI 6轨音源分离")

        import torch
        from demucs.apply import apply_model

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        wav_np = _ensure_stereo_2_x_n(stereo_audio)

        model = self._load_model()
        device = self.get_device()
        model_sr = int(getattr(model, "samplerate", 44100))

        wav_44k = _resample_stereo(wav_np, sr, model_sr)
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
        if acc_components:
            stems_map["accompaniment"] = np.sum(acc_components, axis=0).astype(np.float32)
        else:
            stems_map["accompaniment"] = wav_44k.copy()

        core_rms: dict[str, float] = {}
        for name in CORE_DEMUCS_STEMS:
            arr = stems_map.get(name)
            if arr is not None and arr.size > 0:
                core_rms[name] = float(np.sqrt(np.mean(arr * arr)))
            else:
                core_rms[name] = 0.0
        total_core_rms = sum(core_rms.values()) or 1.0
        core_ratios: dict[str, float] = {
            name: core_rms[name] / total_core_rms for name in CORE_DEMUCS_STEMS
        }

        results: list[dict] = []
        for stem_id in STEM_ORDER:
            stem_arr = stems_map.get(stem_id)
            if stem_arr is None:
                continue
            resampled = _resample_stereo(stem_arr, model_sr, out_sr)
            wav_file = out_path / f"{stem_id}.wav"
            save_wav(resampled, out_sr, wav_file)

            if stem_id == "accompaniment":
                ratio = min(1.0, sum(core_ratios.get(k, 0.0) for k in HARMONIC_ACCOMP_STEMS))
            else:
                ratio = core_ratios.get(stem_id, 0.0)

            spec = STEM_SPECS[stem_id]
            results.append(
                {
                    "id": stem_id,
                    "label": spec["label"],
                    "short_label": spec["short_label"],
                    "description": spec["description"],
                    "energy_ratio": round(float(ratio), 3),
                    "transcribable": bool(spec["transcribable"]),
                    "file_path": wav_file,
                }
            )

        return results


class DisabledStemSeparator:
    """Explicitly disabled stem separator stub for lightweight CPU deployments without FC GPU."""

    MODEL_NAME = "htdemucs_6s"
    backend_type = "disabled"

    def is_available(self) -> bool:
        return False

    def get_device(self) -> str:
        return "disabled"

    def separate_to_dir(self, *_args, **_kwargs) -> list[dict]:
        raise RuntimeError("当前服务器已禁用 AI 6轨分轨（DEMUCS_MODE=disabled）")


class RemoteDemucsStemSeparator:
    """
    Offloads Demucs 6-stem GPU inference to an external Serverless GPU worker
    (e.g., Aliyun Function Compute FC 3.0 GPU) over HTTPS.
    """

    MODEL_NAME = "htdemucs_6s"
    backend_type = "remote"

    def __init__(
        self,
        remote_url: Optional[str] = None,
        token: Optional[str] = None,
        timeout_sec: Optional[float] = None,
        audio_format: Optional[str] = None,
        fallback_local: Optional[bool] = None,
        client_factory: Optional[Callable[[], httpx.Client]] = None,
    ) -> None:
        self.remote_url = (
            (remote_url if remote_url is not None else os.environ.get("DEMUCS_REMOTE_URL", ""))
            .strip()
            .rstrip("/")
        )
        self.token = (
            token if token is not None else os.environ.get("DEMUCS_REMOTE_TOKEN", "")
        ).strip()
        if timeout_sec is not None:
            self.timeout_sec = float(timeout_sec)
        else:
            try:
                self.timeout_sec = float(os.environ.get("DEMUCS_REMOTE_TIMEOUT", "180"))
            except ValueError:
                self.timeout_sec = 180.0

        fmt_raw = (
            audio_format if audio_format is not None else os.environ.get("DEMUCS_REMOTE_FORMAT", "ogg")
        ).lower().strip()
        self.audio_format = fmt_raw if fmt_raw in ("ogg", "flac", "wav") else "ogg"

        if fallback_local is not None:
            self.fallback_local = bool(fallback_local)
        else:
            self.fallback_local = os.environ.get("DEMUCS_REMOTE_FALLBACK_LOCAL", "false").lower() in (
                "1",
                "true",
                "yes",
            )
        self._client_factory = client_factory
        self._local = DemucsStemSeparator()

    def is_available(self) -> bool:
        return bool(self.remote_url) or (self.fallback_local and self._local.is_available())

    def get_device(self) -> str:
        if self.remote_url:
            return "remote-gpu"
        return self._local.get_device()

    def _make_client(self) -> httpx.Client:
        if self._client_factory is not None:
            return self._client_factory()
        return httpx.Client(timeout=self.timeout_sec)

    def _post_with_retry(
        self,
        payload_bytes: bytes,
        filename: str,
        mime: str,
        shifts: int,
        out_sr: int,
    ) -> httpx.Response:
        endpoint = f"{self.remote_url}/separate"
        headers: dict[str, str] = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                with self._make_client() as client:
                    resp = client.post(
                        endpoint,
                        headers=headers,
                        files={"file": (filename, payload_bytes, mime)},
                        data={
                            "shifts": str(shifts),
                            "out_sr": str(out_sr),
                            "stem_format": self.audio_format,
                        },
                    )
                if resp.status_code in (502, 503, 504) and attempt == 0:
                    time.sleep(2.0)
                    continue
                if resp.status_code != 200:
                    detail = resp.text[:240]
                    raise RuntimeError(f"云端 GPU 分轨服务返回 HTTP {resp.status_code}: {detail}")
                return resp
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(2.0)
                    continue
                raise RuntimeError(f"连接云端 GPU 分轨服务失败: {exc}") from exc

        raise RuntimeError(f"云端 GPU 分轨服务调用失败: {last_exc}")

    def separate_to_dir(
        self,
        stereo_audio: np.ndarray,
        sr: int,
        out_dir: str | Path,
        shifts: int = 0,
        out_sr: int = 22050,
    ) -> list[dict]:
        if not self.remote_url:
            if self.fallback_local and self._local.is_available():
                return self._local.separate_to_dir(stereo_audio, sr, out_dir, shifts=shifts, out_sr=out_sr)
            raise RuntimeError("未配置 DEMUCS_REMOTE_URL，无法连接云端 GPU 分轨服务")

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        stereo_44k = _resample_stereo(stereo_audio, sr, 44100)
        payload_bytes, fname, mime = _encode_stereo_bytes(stereo_44k, 44100, fmt=self.audio_format)

        try:
            resp = self._post_with_retry(payload_bytes, fname, mime, shifts=shifts, out_sr=out_sr)
        except Exception:
            if self.fallback_local and self._local.is_available():
                return self._local.separate_to_dir(stereo_audio, sr, out_dir, shifts=shifts, out_sr=out_sr)
            raise

        results: list[dict] = []
        with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
            names = zf.namelist()
            for name in names:
                if name.startswith("/") or ".." in Path(name).parts:
                    raise RuntimeError(f"云端返回了非法的压缩包路径: {name}")

            if "manifest.json" not in names:
                raise RuntimeError("云端 GPU 分轨返回缺少 manifest.json")

            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            by_id: dict[str, dict] = {item["id"]: item for item in manifest.get("stems", [])}

            for stem_id in STEM_ORDER:
                entry = by_id.get(stem_id)
                if not entry:
                    continue
                member_name = entry["filename"]
                if member_name not in names:
                    continue
                raw_stem = zf.read(member_name)
                decoded, stem_sr = sf.read(io.BytesIO(raw_stem), dtype="float32")
                stereo_stem = _ensure_stereo_2_x_n(decoded)
                if stem_sr != out_sr:
                    stereo_stem = _resample_stereo(stereo_stem, stem_sr, out_sr)

                wav_file = out_path / f"{stem_id}.wav"
                save_wav(stereo_stem, out_sr, wav_file)

                spec = STEM_SPECS[stem_id]
                results.append(
                    {
                        "id": stem_id,
                        "label": spec["label"],
                        "short_label": spec["short_label"],
                        "description": spec["description"],
                        "energy_ratio": round(float(entry.get("energy_ratio", 0.0)), 3),
                        "transcribable": bool(entry.get("transcribable", spec["transcribable"])),
                        "file_path": wav_file,
                    }
                )

        if not results:
            raise RuntimeError("云端 GPU 分轨未返回任何有效音轨")
        return results


def create_stem_separator() -> DemucsStemSeparator | RemoteDemucsStemSeparator | DisabledStemSeparator:
    """
    Select stem separation backend from environment variables:
      DEMUCS_MODE = auto | remote | local | disabled
      DEMUCS_REMOTE_URL = https://<your-aliyun-fc-domain>.fcapp.run
    """
    mode = os.environ.get("DEMUCS_MODE", "auto").strip().lower()
    remote_url = os.environ.get("DEMUCS_REMOTE_URL", "").strip()

    if mode == "disabled":
        return DisabledStemSeparator()
    if mode == "remote":
        return RemoteDemucsStemSeparator()
    if mode == "local":
        return DemucsStemSeparator()
    if remote_url:
        return RemoteDemucsStemSeparator()
    return DemucsStemSeparator()
