from __future__ import annotations

import importlib.util
import pathlib
from typing import Optional

import librosa
import numpy as np
import onnxruntime as ort
import scipy.signal

from backend.models import NoteEvent


AUDIO_SAMPLE_RATE = 22050
FFT_HOP = 256
ANNOTATIONS_FPS = AUDIO_SAMPLE_RATE // FFT_HOP  # 86
ANNOT_N_FRAMES = ANNOTATIONS_FPS * 2  # 172
AUDIO_N_SAMPLES = AUDIO_SAMPLE_RATE * 2 - FFT_HOP  # 43844
N_OVERLAPPING_FRAMES = 30
OVERLAP_LEN = N_OVERLAPPING_FRAMES * FFT_HOP  # 7680
HOP_SIZE = AUDIO_N_SAMPLES - OVERLAP_LEN  # 36164
MIDI_OFFSET = 21
MAX_FREQ_IDX = 87


def _find_nmp_onnx_path() -> Optional[pathlib.Path]:
    spec = importlib.util.find_spec("basic_pitch")
    if spec is None or spec.origin is None:
        return None
    bp_dir = pathlib.Path(spec.origin).parent
    onnx_path = bp_dir / "saved_models" / "icassp_2022" / "nmp.onnx"
    return onnx_path if onnx_path.exists() else None


def _model_frames_to_time(n_frames: int) -> np.ndarray:
    original_times = np.arange(n_frames, dtype=np.float64) * (FFT_HOP / AUDIO_SAMPLE_RATE)
    window_numbers = np.floor(np.arange(n_frames, dtype=np.float64) / ANNOT_N_FRAMES)
    window_offset = (FFT_HOP / AUDIO_SAMPLE_RATE) * (
        ANNOT_N_FRAMES - (AUDIO_N_SAMPLES / FFT_HOP)
    ) + 0.0018
    return original_times - (window_offset * window_numbers)


def _get_inferred_onsets(onsets: np.ndarray, frames: np.ndarray, n_diff: int = 2) -> np.ndarray:
    diffs = []
    for n in range(1, n_diff + 1):
        frames_appended = np.concatenate([np.zeros((n, frames.shape[1]), dtype=frames.dtype), frames], axis=0)
        diffs.append(frames_appended[n:, :] - frames_appended[:-n, :])
    frame_diff = np.min(diffs, axis=0)
    frame_diff[frame_diff < 0] = 0.0
    frame_diff[:n_diff, :] = 0.0
    max_fd = float(np.max(frame_diff))
    max_on = float(np.max(onsets))
    if max_fd > 1e-8 and max_on > 1e-8:
        frame_diff = max_on * frame_diff / max_fd
    else:
        frame_diff = np.zeros_like(onsets)
    return np.maximum(onsets, frame_diff)


def _output_to_notes_polyphonic(
    frames: np.ndarray,
    onsets: np.ndarray,
    onset_thresh: float,
    frame_thresh: float,
    min_note_len: int = 6,
    infer_onsets: bool = True,
    min_midi: int = 28,   # E1 (Bass low E)
    max_midi: int = 96,   # C7
    melodia_trick: bool = True,
    energy_tol: int = 10,
) -> list[tuple[int, int, int, float]]:
    n_frames = frames.shape[0]
    if n_frames < 3:
        return []

    frames = frames.copy()
    onsets = onsets.copy()

    # Constrain pitch range
    min_idx = max(0, min_midi - MIDI_OFFSET)
    max_idx = min(MAX_FREQ_IDX + 1, max_midi - MIDI_OFFSET + 1)
    onsets[:, :min_idx] = 0.0
    frames[:, :min_idx] = 0.0
    onsets[:, max_idx:] = 0.0
    frames[:, max_idx:] = 0.0

    if infer_onsets:
        onsets = _get_inferred_onsets(onsets, frames)

    peak_thresh_mat = np.zeros_like(onsets)
    peaks = scipy.signal.argrelmax(onsets, axis=0)
    peak_thresh_mat[peaks] = onsets[peaks]

    onset_idx = np.where(peak_thresh_mat >= onset_thresh)
    onset_time_idx = onset_idx[0][::-1]
    onset_freq_idx = onset_idx[1][::-1]

    remaining_energy = frames.copy()
    note_events: list[tuple[int, int, int, float]] = []

    for note_start_idx, freq_idx in zip(onset_time_idx, onset_freq_idx):
        if note_start_idx >= n_frames - 1:
            continue
        i = int(note_start_idx) + 1
        k = 0
        while i < n_frames - 1 and k < energy_tol:
            if remaining_energy[i, freq_idx] < frame_thresh:
                k += 1
            else:
                k = 0
            i += 1
        i -= k
        if i - int(note_start_idx) <= min_note_len:
            continue

        remaining_energy[note_start_idx:i, freq_idx] = 0.0
        if freq_idx < MAX_FREQ_IDX:
            remaining_energy[note_start_idx:i, freq_idx + 1] = 0.0
        if freq_idx > 0:
            remaining_energy[note_start_idx:i, freq_idx - 1] = 0.0

        amp = float(np.mean(frames[note_start_idx:i, freq_idx]))
        note_events.append((int(note_start_idx), int(i), int(freq_idx + MIDI_OFFSET), amp))

    if melodia_trick:
        energy_shape = remaining_energy.shape
        guard = 0
        while float(np.max(remaining_energy)) > frame_thresh and guard < 2000:
            guard += 1
            i_mid, freq_idx = np.unravel_index(np.argmax(remaining_energy), energy_shape)
            i_mid = int(i_mid)
            freq_idx = int(freq_idx)
            remaining_energy[i_mid, freq_idx] = 0.0

            i = i_mid + 1
            k = 0
            while i < n_frames - 1 and k < energy_tol:
                if remaining_energy[i, freq_idx] < frame_thresh:
                    k += 1
                else:
                    k = 0
                remaining_energy[i, freq_idx] = 0.0
                if freq_idx < MAX_FREQ_IDX:
                    remaining_energy[i, freq_idx + 1] = 0.0
                if freq_idx > 0:
                    remaining_energy[i, freq_idx - 1] = 0.0
                i += 1
            i_end = max(i_mid, i - 1 - k)

            i = i_mid - 1
            k = 0
            while i > 0 and k < energy_tol:
                if remaining_energy[i, freq_idx] < frame_thresh:
                    k += 1
                else:
                    k = 0
                remaining_energy[i, freq_idx] = 0.0
                if freq_idx < MAX_FREQ_IDX:
                    remaining_energy[i, freq_idx + 1] = 0.0
                if freq_idx > 0:
                    remaining_energy[i, freq_idx - 1] = 0.0
                i -= 1
            i_start = max(0, i + 1 + k)

            if i_end - i_start <= min_note_len:
                continue

            amp = float(np.mean(frames[i_start:i_end, freq_idx]))
            note_events.append((i_start, i_end, int(freq_idx + MIDI_OFFSET), amp))

    return note_events


def _suppress_harmonic_ghosts(notes: list[NoteEvent]) -> list[NoteEvent]:
    """Suppress weak +12 semitone harmonic overtones triggered simultaneously with fundamentals."""
    if len(notes) < 2:
        return notes
    notes_sorted = sorted(notes, key=lambda n: (n.start_time, n.midi))
    keep = [True] * len(notes_sorted)
    for i, low in enumerate(notes_sorted):
        if not keep[i]:
            continue
        for j in range(i + 1, len(notes_sorted)):
            high = notes_sorted[j]
            if high.start_time - low.start_time > 0.045:
                break
            if high.midi == low.midi + 12:
                if high.confidence < 0.45 and high.confidence < 0.55 * low.confidence:
                    keep[j] = False
            elif high.midi == low.midi and abs(high.start_time - low.start_time) < 0.045:
                # Merge duplicate pitch onset
                if high.confidence <= low.confidence:
                    low.end_time = max(low.end_time, high.end_time)
                    keep[j] = False
                else:
                    high.end_time = max(high.end_time, low.end_time)
                    keep[i] = False
                    break
    return [n for n, k in zip(notes_sorted, keep) if k]


class BasicPitchONNXTranscriber:
    """Polyphonic audio-to-MIDI transcriber backed by Spotify Basic Pitch ONNX."""

    _session: Optional[ort.InferenceSession] = None
    _onnx_path: Optional[pathlib.Path] = _find_nmp_onnx_path()

    @classmethod
    def is_available(cls) -> bool:
        return cls._onnx_path is not None and cls._onnx_path.exists()

    @classmethod
    def _get_session(cls) -> ort.InferenceSession:
        if cls._session is None:
            if not cls.is_available():
                raise RuntimeError("Basic Pitch ONNX 模型文件未找到")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            cls._session = ort.InferenceSession(
                str(cls._onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        return cls._session

    def predict_activations(self, audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
        """Run Basic Pitch ONNX sliding-window inference and return (frames, onsets)."""
        if sr != AUDIO_SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=AUDIO_SAMPLE_RATE)
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        original_length = len(audio)
        if original_length == 0:
            return np.zeros((0, 88), dtype=np.float32), np.zeros((0, 88), dtype=np.float32)

        padded = np.concatenate(
            [np.zeros((OVERLAP_LEN // 2,), dtype=np.float32), audio],
            axis=0,
        )

        windows: list[np.ndarray] = []
        for i in range(0, padded.shape[0], HOP_SIZE):
            w = padded[i : i + AUDIO_N_SAMPLES]
            if len(w) < AUDIO_N_SAMPLES:
                w = np.pad(w, (0, AUDIO_N_SAMPLES - len(w)))
            windows.append(w[:, np.newaxis])

        batch_x = np.stack(windows, axis=0).astype(np.float32)
        sess = self._get_session()

        note_chunks = []
        onset_chunks = []
        batch_size = 8
        for start in range(0, len(batch_x), batch_size):
            sub = batch_x[start : start + batch_size]
            note_out, onset_out = sess.run(
                ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
                {"serving_default_input_2:0": sub},
            )
            note_chunks.append(note_out)
            onset_chunks.append(onset_out)

        notes_batched = np.concatenate(note_chunks, axis=0)
        onsets_batched = np.concatenate(onset_chunks, axis=0)

        n_olap = N_OVERLAPPING_FRAMES // 2
        notes_trimmed = notes_batched[:, n_olap:-n_olap, :]
        onsets_trimmed = onsets_batched[:, n_olap:-n_olap, :]

        n_orig_frames = max(1, int(np.floor(original_length * (ANNOTATIONS_FPS / AUDIO_SAMPLE_RATE))))
        frames_flat = notes_trimmed.reshape(-1, 88)[:n_orig_frames, :]
        onsets_flat = onsets_trimmed.reshape(-1, 88)[:n_orig_frames, :]
        return frames_flat, onsets_flat

    def decode_activations(
        self,
        frames: np.ndarray,
        onsets: np.ndarray,
        sensitivity: float = 0.5,
    ) -> list[NoteEvent]:
        if frames.shape[0] < 3:
            return []
        sens = float(np.clip(sensitivity, 0.05, 0.95))
        onset_thresh = float(np.clip(0.75 - 0.50 * sens, 0.22, 0.72))
        frame_thresh = float(np.clip(0.50 - 0.34 * sens, 0.14, 0.48))

        raw_notes = _output_to_notes_polyphonic(
            frames=frames,
            onsets=onsets,
            onset_thresh=onset_thresh,
            frame_thresh=frame_thresh,
            min_note_len=5,
            infer_onsets=True,
            melodia_trick=True,
        )
        times_s = _model_frames_to_time(frames.shape[0])
        events: list[NoteEvent] = []
        for s_idx, e_idx, midi, amp in raw_notes:
            s_idx = max(0, min(s_idx, len(times_s) - 1))
            e_idx = max(s_idx + 1, min(e_idx, len(times_s) - 1))
            st = max(0.0, float(times_s[s_idx]))
            et = max(st + 0.06, float(times_s[e_idx]))
            events.append(
                NoteEvent(
                    start_time=round(st, 4),
                    end_time=round(et, 4),
                    midi=int(midi),
                    confidence=round(float(np.clip(amp, 0.05, 1.0)), 3),
                )
            )
        events = _suppress_harmonic_ghosts(events)
        events.sort(key=lambda n: (n.start_time, -n.midi))
        return events

    def transcribe(
        self,
        audio: np.ndarray,
        sr: int = AUDIO_SAMPLE_RATE,
        sensitivity: float = 0.5,
    ) -> list[NoteEvent]:
        frames, onsets = self.predict_activations(audio, sr)
        return self.decode_activations(frames, onsets, sensitivity=sensitivity)
