from __future__ import annotations

from pathlib import Path
from typing import Optional

import av
import numpy as np
import soundfile as sf

from backend.models import DemoTrackInfo


MAX_AUDIO_SECONDS = 300.0  # Safety cap: 5 minutes max per clip


def decode_audio_file(
    file_path: str | Path,
    target_sr: int = 22050,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
) -> tuple[np.ndarray, int, float]:
    """
    Decode any common audio format (MP3, WAV, FLAC, M4A, OGG, AAC, WebM)
    to mono float32 numpy array at target_sr using PyAV (bundled FFmpeg).

    Returns:
        (trimmed_audio_f32, target_sr, full_duration_sec)
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise ValueError("音频文件不存在")

    chunks: list[np.ndarray] = []
    try:
        with av.open(str(path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise ValueError("文件中未检测到音频轨道，请上传有效的音频文件")
            stream = audio_streams[0]
            resampler = av.AudioResampler(
                format="flt",
                layout="mono",
                rate=target_sr,
            )
            for frame in container.decode(stream):
                resampled_frames = resampler.resample(frame)
                for rf in resampled_frames:
                    arr = rf.to_ndarray()
                    chunks.append(arr.reshape(-1).astype(np.float32, copy=False))
            # Flush resampler
            for rf in resampler.resample(None):
                arr = rf.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32, copy=False))
    except av.AVError as exc:
        raise ValueError(f"无法解码该音频文件，请确认格式正确 ({exc})") from exc

    if not chunks:
        raise ValueError("音频文件为空或无法读取采样数据")

    audio = np.concatenate(chunks).astype(np.float32, copy=False)
    if audio.size < int(0.15 * target_sr):
        raise ValueError("音频时长过短（至少需要 0.15 秒）")

    # Sanitize NaN/Inf
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    full_duration = float(len(audio)) / float(target_sr)

    # Apply trim window
    trim_start = max(0.0, float(start_sec))
    trim_end = full_duration if end_sec is None else min(full_duration, float(end_sec))
    if trim_end <= trim_start + 0.15:
        trim_start = 0.0
        trim_end = full_duration

    if trim_end - trim_start > MAX_AUDIO_SECONDS:
        trim_end = trim_start + MAX_AUDIO_SECONDS

    start_idx = int(round(trim_start * target_sr))
    end_idx = int(round(trim_end * target_sr))
    trimmed = audio[start_idx:end_idx]

    if trimmed.size < int(0.15 * target_sr):
        raise ValueError("裁剪后的音频片段过短")

    peak = float(np.max(np.abs(trimmed)))
    if peak > 1.0:
        trimmed = trimmed / peak

    return trimmed, target_sr, full_duration


def decode_audio_stereo(
    file_path: str | Path,
    target_sr: int = 44100,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
) -> tuple[np.ndarray, int, float]:
    """
    Decode any common audio format (MP3, WAV, FLAC, M4A, OGG, AAC, WebM)
    to stereo float32 numpy array of shape (2, N) at target_sr using PyAV.

    Returns:
        (trimmed_stereo_f32_2_x_N, target_sr, full_duration_sec)
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise ValueError("音频文件不存在")

    chunks: list[np.ndarray] = []
    try:
        with av.open(str(path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise ValueError("文件中未检测到音频轨道，请上传有效的音频文件")
            stream = audio_streams[0]
            resampler = av.AudioResampler(
                format="fltp",
                layout="stereo",
                rate=target_sr,
            )

            def _normalize_chunk(arr: np.ndarray) -> np.ndarray:
                a = arr.astype(np.float32, copy=False)
                if a.ndim == 1:
                    return np.stack([a, a], axis=0)
                if a.shape[0] == 2:
                    return a
                if a.shape[1] == 2:
                    return a.T
                if a.shape[0] == 1:
                    return np.vstack([a, a])
                return a[:2, :]

            for frame in container.decode(stream):
                for rf in resampler.resample(frame):
                    chunks.append(_normalize_chunk(rf.to_ndarray()))
            # Flush resampler
            for rf in resampler.resample(None):
                chunks.append(_normalize_chunk(rf.to_ndarray()))
    except av.AVError as exc:
        raise ValueError(f"无法解码该音频文件，请确认格式正确 ({exc})") from exc

    if not chunks:
        raise ValueError("音频文件为空或无法读取采样数据")

    audio = np.concatenate(chunks, axis=1).astype(np.float32, copy=False)
    n_total = audio.shape[1]
    if n_total < int(0.15 * target_sr):
        raise ValueError("音频时长过短（至少需要 0.15 秒）")

    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    full_duration = float(n_total) / float(target_sr)

    trim_start = max(0.0, float(start_sec))
    trim_end = full_duration if end_sec is None else min(full_duration, float(end_sec))
    if trim_end <= trim_start + 0.15:
        trim_start = 0.0
        trim_end = full_duration

    if trim_end - trim_start > MAX_AUDIO_SECONDS:
        trim_end = trim_start + MAX_AUDIO_SECONDS

    start_idx = int(round(trim_start * target_sr))
    end_idx = int(round(trim_end * target_sr))
    trimmed = audio[:, start_idx:end_idx]

    if trimmed.shape[1] < int(0.15 * target_sr):
        raise ValueError("裁剪后的音频片段过短")

    peak = float(np.max(np.abs(trimmed)))
    if peak > 1.0:
        trimmed = trimmed / peak

    return trimmed, target_sr, full_duration


def save_wav(audio: np.ndarray, sr: int, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 2 and data.shape[0] in (1, 2) and data.shape[1] > 2:
        data = data.T
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 0.99:
        data = data * (0.98 / peak)
    sf.write(str(path), data, sr, subtype="PCM_16")
    return path


def compute_waveform_peaks(audio: np.ndarray, num_bars: int = 200) -> list[float]:
    if audio.size == 0 or num_bars <= 0:
        return [0.0] * max(1, num_bars)
    n = len(audio)
    if n < num_bars:
        vals = np.abs(audio)
        m = float(np.max(vals)) or 1.0
        padded = np.pad(vals / m, (0, num_bars - n))
        return [round(float(x), 4) for x in padded]

    edges = np.linspace(0, n, num_bars + 1, dtype=int)
    peaks = np.zeros(num_bars, dtype=np.float32)
    for i in range(num_bars):
        seg = audio[edges[i] : edges[i + 1]]
        if seg.size > 0:
            rms = float(np.sqrt(np.mean(seg * seg)))
            mx = float(np.max(np.abs(seg)))
            peaks[i] = 0.65 * mx + 0.35 * rms
    global_max = float(np.max(peaks)) or 1.0
    peaks = np.clip(peaks / global_max, 0.0, 1.0)
    return [round(float(x), 4) for x in peaks]


# ---------------------------------------------------------------------------
# Realistic Karplus-Strong Acoustic Demo Generator
# ---------------------------------------------------------------------------

def _midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _karplus_strong_pluck(
    midi: int,
    duration_sec: float,
    sr: int = 44100,
    velocity: float = 0.75,
    brightness: float = 0.55,
    decay: float = 0.9965,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Synthesize a realistic plucked acoustic string note."""
    if rng is None:
        rng = np.random.default_rng(midi)
    freq = _midi_to_hz(midi)
    n_samples = max(128, int(round(duration_sec * sr)))
    period = max(2, int(round(sr / freq - 0.5)))

    # Initial excitation: filtered noise burst + subtle fundamental sine for body clarity
    noise = rng.uniform(-1.0, 1.0, size=period).astype(np.float64)
    # 1-pole lowpass smooths harsh high-freq buzz according to brightness
    lp = np.zeros(period, dtype=np.float64)
    alpha = float(np.clip(brightness, 0.15, 0.92))
    prev = 0.0
    for i in range(period):
        prev = alpha * noise[i] + (1.0 - alpha) * prev
        lp[i] = prev
    t_init = np.arange(period, dtype=np.float64) / sr
    lp = 0.68 * lp + 0.32 * np.sin(2.0 * np.pi * freq * t_init)
    lp -= np.mean(lp)

    buf = lp.copy()
    out = np.zeros(n_samples, dtype=np.float64)
    idx = 0
    # Slight pitch-dependent damping so high notes decay naturally faster than bass
    eff_decay = decay - max(0.0, (midi - 55) * 0.00012)
    eff_decay = float(np.clip(eff_decay, 0.985, 0.9985))

    for n in range(n_samples):
        curr = buf[idx]
        nxt = buf[(idx + 1) % period]
        out[n] = curr
        buf[idx] = eff_decay * (0.5 * (curr + nxt))
        idx = (idx + 1) % period

    # Add gentle attack & tail fade to avoid clicks
    attack_len = min(int(0.004 * sr), n_samples // 4)
    release_len = min(int(0.035 * sr), n_samples // 3)
    if attack_len > 1:
        out[:attack_len] *= np.linspace(0.0, 1.0, attack_len)
    if release_len > 1:
        out[-release_len:] *= np.linspace(1.0, 0.0, release_len)

    peak = float(np.max(np.abs(out))) or 1.0
    return (out / peak * velocity).astype(np.float32)


def _render_sequence(
    events: list[tuple[float, float, int, float]],
    total_sec: float,
    sr: int = 44100,
    brightness: float = 0.55,
    decay: float = 0.9965,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mix = np.zeros(int(round((total_sec + 0.8) * sr)), dtype=np.float32)
    for start_sec, dur_sec, midi, vel in events:
        note_audio = _karplus_strong_pluck(
            midi=midi,
            duration_sec=dur_sec,
            sr=sr,
            velocity=vel,
            brightness=brightness,
            decay=decay,
            rng=rng,
        )
        start_idx = max(0, int(round(start_sec * sr)))
        end_idx = min(len(mix), start_idx + len(note_audio))
        if end_idx > start_idx:
            mix[start_idx:end_idx] += note_audio[: end_idx - start_idx]
    peak = float(np.max(np.abs(mix))) or 1.0
    mix = (mix / peak) * 0.86
    return mix


DEMO_METADATA: list[dict] = [
    {
        "id": "twinkle_fingerstyle",
        "title": "《小星星》指弹练习",
        "subtitle": "C大调 · 100 BPM · 清爽旋律与低音对位",
        "bpm": 100.0,
        "key": "C Major",
        "recommended_instrument": "guitar",
        "tags": ["入门推荐", "指弹独奏", "4/4拍"],
    },
    {
        "id": "canon_arpeggio",
        "title": "卡农风分解和弦 (C-G-Am-Em-F-C-F-G)",
        "subtitle": "C大调 · 96 BPM · 经典八小节吉他分解琶音",
        "bpm": 96.0,
        "key": "C Major",
        "recommended_instrument": "guitar",
        "tags": ["分解和弦", "指弹进阶", "多声部"],
    },
    {
        "id": "sunny_ukulele",
        "title": "晴日民谣弹唱 (G-Em-C-D)",
        "subtitle": "G大调 · 112 BPM · 尤克里里清亮扫弦与旋律",
        "bpm": 112.0,
        "key": "G Major",
        "recommended_instrument": "ukulele",
        "tags": ["尤克里里", "民谣弹唱", "轻快律动"],
    },
    {
        "id": "pop_band_mix",
        "title": "流行乐队完整混音 (人声+鼓+贝斯+吉他)",
        "subtitle": "C大调 · 108 BPM · 立体声四件套完整编曲，适合测试 AI 6轨分轨",
        "bpm": 108.0,
        "key": "C Major",
        "recommended_instrument": "guitar",
        "tags": ["完整编曲", "AI 6轨分轨", "流行摇滚"],
    },
]


def _build_twinkle_events(bpm: float = 100.0) -> tuple[list[tuple[float, float, int, float]], float]:
    beat = 60.0 / bpm
    # Melody: C4 C4 G4 G4 A4 A4 G4- | F4 F4 E4 E4 D4 D4 C4-
    # (beat_offset, dur_beats, midi, vel)
    melody = [
        (0, 1.0, 60, 0.85), (1, 1.0, 60, 0.80), (2, 1.0, 67, 0.85), (3, 1.0, 67, 0.80),
        (4, 1.0, 69, 0.85), (5, 1.0, 69, 0.80), (6, 2.0, 67, 0.88),
        (8, 1.0, 65, 0.85), (9, 1.0, 65, 0.80), (10, 1.0, 64, 0.85), (11, 1.0, 64, 0.80),
        (12, 1.0, 62, 0.85), (13, 1.0, 62, 0.80), (14, 2.0, 60, 0.90),
    ]
    # Thumb bassline (C, C, F, C, F, C, G, C)
    bass = [
        (0, 2.0, 48, 0.65), (2, 2.0, 48, 0.60),
        (4, 2.0, 53, 0.65), (6, 2.0, 48, 0.62),
        (8, 2.0, 53, 0.65), (10, 2.0, 48, 0.62),
        (12, 2.0, 43, 0.66), (14, 2.0, 48, 0.70),
    ]
    events = [(b * beat, d * beat * 1.15, m, v) for b, d, m, v in melody + bass]
    return events, 16 * beat


def _build_canon_events(bpm: float = 96.0) -> tuple[list[tuple[float, float, int, float]], float]:
    beat = 60.0 / bpm
    chords = [
        # (bass, inner1, inner2, melody)
        (48, 55, 60, 64),  # C
        (43, 50, 55, 62),  # G
        (45, 52, 57, 60),  # Am
        (40, 47, 52, 59),  # Em
        (41, 48, 53, 57),  # F
        (48, 55, 60, 64),  # C
        (41, 48, 53, 57),  # F
        (43, 50, 55, 62),  # G
    ]
    events: list[tuple[float, float, int, float]] = []
    progression = chords + [
        (41, 48, 53, 65),  # F
        (43, 50, 55, 62),  # G
        (48, 55, 60, 64),  # C
        (48, 55, 60, 72),  # C high resolve
    ]
    for i, (b, i1, i2, mel) in enumerate(progression):
        t0 = i * 2.0  # 2 beats per chord -> 12 * 2 = 24 beats = 15.0s at 96 BPM
        events.append((t0 * beat, 1.8 * beat, b, 0.72))
        events.append(((t0 + 0.5) * beat, 1.1 * beat, i1, 0.58))
        events.append(((t0 + 1.0) * beat, 1.2 * beat, mel, 0.85))
        events.append(((t0 + 1.5) * beat, 0.9 * beat, i2, 0.62))
    return [(s, d, m, v) for s, d, m, v in events], 24 * beat


def _build_sunny_ukulele_events(bpm: float = 112.0) -> tuple[list[tuple[float, float, int, float]], float]:
    beat = 60.0 / bpm
    bars = [
        ([67, 71, 74], [74, 76, 74, 71]),   # G chord + melody D5 E5 D5 B4
        ([64, 67, 71], [71, 74, 71, 67]),   # Em chord + melody B4 D5 B4 G4
        ([60, 64, 67], [72, 74, 72, 69]),   # C chord + melody C5 D5 C5 A4
        ([62, 66, 69], [69, 71, 74, 74]),   # D chord + melody A4 B4 D5 D5
        ([67, 71, 74], [79, 78, 76, 74]),   # G high + melody G5 F#5 E5 D5
        ([60, 64, 67], [72, 71, 69, 67]),   # C->G cadence
    ]
    events: list[tuple[float, float, int, float]] = []
    for bar_idx, (triad, mel_line) in enumerate(bars):
        bar_beat = bar_idx * 4.0
        for strum_b, vel in [(0.0, 0.60), (1.5, 0.52), (2.5, 0.56), (3.5, 0.50)]:
            for idx_s, p in enumerate(triad):
                events.append(((bar_beat + strum_b) * beat + idx_s * 0.012, 0.9 * beat, p, vel))
        for step_i, mp in enumerate(mel_line):
            events.append(((bar_beat + step_i) * beat, 0.95 * beat, mp, 0.86))
    return events, 24 * beat


def _render_pop_band_mix(bpm: float = 108.0, sr: int = 44100) -> np.ndarray:
    """
    Render a realistic 8-bar stereo 4-piece pop band mix (Drums + Bass + Vocals + Wide Guitar)
    in C Major (C - G - Am - F x 2) for testing Meta Demucs 6-stem AI separation.
    """
    beat = 60.0 / bpm
    total_beats = 32  # 8 bars * 4 beats (~17.78s)
    n_samples = int(round((total_beats * beat + 0.5) * sr))
    rng = np.random.default_rng(707)

    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)

    def _add_mono(buf: np.ndarray, start_s: int, gain_l: float, gain_r: float) -> None:
        end_s = min(n_samples, start_s + len(buf))
        if end_s <= start_s:
            return
        seg = buf[: end_s - start_s]
        left[start_s:end_s] += seg * gain_l
        right[start_s:end_s] += seg * gain_r

    # Pre-synthesize reusable drum hits
    kick_len = int(0.24 * sr)
    tk = np.arange(kick_len, dtype=np.float64) / sr
    kick_freq = 46.0 + 84.0 * np.exp(-tk / 0.032)
    kick_phase = 2.0 * np.pi * np.cumsum(kick_freq) / sr
    kick_wave = np.sin(kick_phase) * np.exp(-tk / 0.085) * 0.58

    snare_len = int(0.18 * sr)
    ts = np.arange(snare_len, dtype=np.float64) / sr
    snare_noise = rng.uniform(-1.0, 1.0, size=snare_len) * np.exp(-ts / 0.055)
    snare_tone = np.sin(2.0 * np.pi * 188.0 * ts) * np.exp(-ts / 0.045)
    snare_wave = (0.42 * snare_noise + 0.34 * snare_tone) * 0.42

    hh_len = int(0.065 * sr)
    th = np.arange(hh_len, dtype=np.float64) / sr
    raw_hh = rng.uniform(-1.0, 1.0, size=hh_len)
    hh_hp = np.concatenate([[0.0], np.diff(raw_hh)])  # simple 1st-order highpass
    hh_wave = hh_hp * np.exp(-th / 0.018) * 0.14

    for b in range(total_beats):
        pos = int(round(b * beat * sr))
        if b % 2 == 0:
            _add_mono(kick_wave, pos, 0.9, 0.9)
        else:
            _add_mono(snare_wave, pos, 0.85, 0.85)
        _add_mono(hh_wave, pos, 0.72, 0.72)
        pos_half = int(round((b + 0.5) * beat * sr))
        _add_mono(hh_wave * 0.75, pos_half, 0.72, 0.72)

    # Chord progression per bar: C, G, Am, F repeated twice
    bars = [
        {"bass": 48, "guitar": [48, 55, 60, 64, 67], "mel": [(0.0, 1.0, 64), (1.0, 1.0, 67), (2.0, 1.5, 72), (3.5, 0.5, 71)]},
        {"bass": 43, "guitar": [43, 50, 55, 59, 62], "mel": [(0.0, 1.0, 71), (1.0, 1.0, 69), (2.0, 2.0, 67)]},
        {"bass": 45, "guitar": [45, 52, 57, 60, 64], "mel": [(0.0, 1.0, 69), (1.0, 1.0, 72), (2.0, 1.5, 76), (3.5, 0.5, 74)]},
        {"bass": 41, "guitar": [41, 48, 53, 57, 60], "mel": [(0.0, 1.0, 72), (1.0, 1.0, 69), (2.0, 2.0, 67)]},
        {"bass": 48, "guitar": [48, 55, 60, 64, 67], "mel": [(0.0, 0.5, 67), (0.5, 1.0, 72), (1.5, 1.0, 74), (2.5, 1.5, 76)]},
        {"bass": 43, "guitar": [43, 50, 55, 59, 62], "mel": [(0.0, 1.0, 74), (1.0, 1.0, 72), (2.0, 2.0, 71)]},
        {"bass": 45, "guitar": [45, 52, 57, 60, 64], "mel": [(0.0, 1.0, 69), (1.0, 1.0, 71), (2.0, 1.0, 72), (3.0, 1.0, 74)]},
        {"bass": 48, "guitar": [48, 55, 60, 64, 72], "mel": [(0.0, 1.0, 76), (1.0, 1.0, 74), (2.0, 2.0, 72)]},
    ]

    for bar_idx, spec in enumerate(bars):
        bar_b = bar_idx * 4.0

        # 1. Center bass guitar (beats 1, 2.5, 3)
        for off_b, dur_b, vel in [(0.0, 1.4, 0.65), (1.5, 0.5, 0.45), (2.0, 1.6, 0.60)]:
            dur_s = int(round(dur_b * beat * sr))
            tb = np.arange(dur_s, dtype=np.float64) / sr
            fb = _midi_to_hz(spec["bass"])
            wave_b = (
                0.76 * np.sin(2.0 * np.pi * fb * tb)
                + 0.24 * np.sin(2.0 * np.pi * (2.0 * fb) * tb)
            )
            env_b = np.minimum(1.0, tb / 0.012) * np.exp(-tb / (dur_b * beat * 0.65))
            pos = int(round((bar_b + off_b) * beat * sr))
            _add_mono(wave_b * env_b * vel * 0.52, pos, 0.9, 0.9)

        # 2. Wide stereo Karplus-Strong guitar arpeggio + light strum
        g_notes = spec["guitar"]
        arp_pattern = [
            (0.0, g_notes[0], 1.6, 0.78, 0.85, 0.35),
            (0.5, g_notes[1], 1.1, 0.64, 0.35, 0.85),
            (1.0, g_notes[2], 1.1, 0.68, 0.82, 0.38),
            (1.5, g_notes[3], 1.0, 0.66, 0.38, 0.82),
            (2.0, g_notes[4], 1.2, 0.72, 0.85, 0.32),
            (2.5, g_notes[2], 1.0, 0.62, 0.32, 0.85),
            (3.0, g_notes[3], 1.1, 0.66, 0.80, 0.40),
            (3.5, g_notes[1], 0.9, 0.58, 0.40, 0.80),
        ]
        for off_b, midi_g, dur_b, vel, gl, gr in arp_pattern:
            pluck = _karplus_strong_pluck(
                midi=midi_g,
                duration_sec=dur_b * beat,
                sr=sr,
                velocity=vel,
                brightness=0.58,
                decay=0.9968,
                rng=rng,
            ).astype(np.float64)
            pos = int(round((bar_b + off_b) * beat * sr))
            _add_mono(pluck * 0.48, pos, gl, gr)

        # 3. Expressive centered vocal lead (vibrato + formant harmonics)
        for off_b, dur_b, midi_v in spec["mel"]:
            dur_sec = dur_b * beat * 0.94
            n_v = max(128, int(round(dur_sec * sr)))
            tv = np.arange(n_v, dtype=np.float64) / sr
            fv = _midi_to_hz(midi_v)
            vibrato = 1.0 + 0.0055 * np.sin(2.0 * np.pi * 5.2 * tv) * np.clip(tv / 0.18, 0.0, 1.0)
            phase_v = 2.0 * np.pi * np.cumsum(fv * vibrato) / sr
            vocal_wave = (
                0.62 * np.sin(phase_v)
                + 0.28 * np.sin(2.0 * phase_v)
                + 0.14 * np.sin(3.0 * phase_v)
                + 0.06 * np.sin(4.0 * phase_v)
            )
            att = np.clip(tv / 0.045, 0.0, 1.0)
            rel = np.clip((dur_sec - tv) / 0.06, 0.0, 1.0)
            env_v = att * rel * (0.88 + 0.12 * np.exp(-tv / 0.4))
            pos = int(round((bar_b + off_b) * beat * sr))
            _add_mono(vocal_wave * env_v * 0.38, pos, 0.9, 0.9)

    stereo = np.stack([left, right], axis=0).astype(np.float32)
    peak = float(np.max(np.abs(stereo))) or 1.0
    stereo = (stereo / peak) * 0.88
    return stereo


def ensure_demo_tracks(demo_dir: str | Path) -> list[DemoTrackInfo]:
    """Generate cached Karplus-Strong demo WAV files if missing and return metadata."""
    out_dir = Path(demo_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = 44100

    builders = {
        "twinkle_fingerstyle": (_build_twinkle_events, 0.50, 0.9965, 101),
        "canon_arpeggio": (_build_canon_events, 0.54, 0.9968, 202),
        "sunny_ukulele": (_build_sunny_ukulele_events, 0.68, 0.9935, 303),
    }

    infos: list[DemoTrackInfo] = []
    for meta in DEMO_METADATA:
        did = meta["id"]
        wav_path = out_dir / f"{did}.wav"
        if not wav_path.exists() or wav_path.stat().st_size < 1000:
            if did == "pop_band_mix":
                audio = _render_pop_band_mix(bpm=meta["bpm"], sr=sr)
            else:
                builder_fn, brightness, decay, seed = builders[did]
                events, total_sec = builder_fn(meta["bpm"])
                audio = _render_sequence(
                    events=events,
                    total_sec=total_sec,
                    sr=sr,
                    brightness=brightness,
                    decay=decay,
                    seed=seed,
                )
            save_wav(audio, sr, wav_path)
            duration = float(audio.shape[-1]) / float(sr)
        else:
            info = sf.info(str(wav_path))
            duration = float(info.duration)

        infos.append(
            DemoTrackInfo(
                id=did,
                title=meta["title"],
                subtitle=meta["subtitle"],
                duration=round(duration, 2),
                bpm=meta["bpm"],
                key=meta["key"],
                recommended_instrument=meta["recommended_instrument"],
                tags=meta["tags"],
                audio_url=f"/api/demos/{did}/audio",
            )
        )
    return infos
