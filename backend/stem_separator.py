from __future__ import annotations

import importlib.util
from pathlib import Path
import threading

import numpy as np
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


def _resample_stereo(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    left = soxr.resample(audio[0].astype(np.float32, copy=False), orig_sr, target_sr)
    right = soxr.resample(audio[1].astype(np.float32, copy=False), orig_sr, target_sr)
    n = min(len(left), len(right))
    return np.stack([left[:n], right[:n]], axis=0).astype(np.float32, copy=False)


class DemucsStemSeparator:
    """Singleton wrapper around Meta Demucs v4 (htdemucs_6s) 6-stem AI separation."""

    MODEL_NAME = "htdemucs_6s"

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

        wav_np = np.asarray(stereo_audio, dtype=np.float32)
        if wav_np.ndim == 1:
            wav_np = np.stack([wav_np, wav_np], axis=0)
        elif wav_np.ndim == 2 and wav_np.shape[0] != 2 and wav_np.shape[1] == 2:
            wav_np = wav_np.T
        elif wav_np.ndim == 2 and wav_np.shape[0] == 1:
            wav_np = np.vstack([wav_np, wav_np])
        wav_np = np.nan_to_num(wav_np[:2], nan=0.0, posinf=0.0, neginf=0.0)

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
