from __future__ import annotations

from typing import Optional

import librosa
import numpy as np
import scipy.signal

from backend.models import NoteEvent


DSP_MIN_MIDI = 28   # E1
DSP_N_BINS = 69     # E1 (28) .. C7 (96)
DSP_HOP = 512


class DSPTranscriber:
    """Signal-processing transcriber combining HPSS, CQT peak picking, harmonic suppression, and pYIN."""

    def transcribe(
        self,
        audio: np.ndarray,
        sr: int = 22050,
        sensitivity: float = 0.5,
        y_harm: Optional[np.ndarray] = None,
    ) -> list[NoteEvent]:
        if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-6:
            return []

        if y_harm is None:
            y_harm, _ = librosa.effects.hpss(audio)

        duration = float(len(audio)) / float(sr)
        sens = float(np.clip(sensitivity, 0.05, 0.95))

        # 1. Compute CQT magnitude (MIDI 28..96)
        C = np.abs(
            librosa.cqt(
                y_harm,
                sr=sr,
                hop_length=DSP_HOP,
                fmin=float(librosa.midi_to_hz(DSP_MIN_MIDI)),
                n_bins=DSP_N_BINS,
                bins_per_octave=12,
            )
        )
        n_frames = C.shape[1]
        if n_frames < 3:
            return []

        frame_times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=DSP_HOP)
        global_max = float(np.max(C))
        if global_max <= 1e-7:
            return []

        # 2. Onset segmentation
        onset_delta = float(np.clip(0.16 - 0.11 * sens, 0.03, 0.16))
        onset_frames = librosa.onset.onset_detect(
            y=audio,
            sr=sr,
            hop_length=DSP_HOP,
            backtrack=True,
            delta=onset_delta,
            wait=3,
        )
        onset_list = [int(f) for f in onset_frames if 0 <= f < n_frames - 1]
        if not onset_list or onset_list[0] > 3:
            # Check if start of file already has energy
            if float(np.max(C[:, : min(5, n_frames)])) > 0.18 * global_max:
                onset_list.insert(0, 0)
        onset_list = sorted(set(onset_list))

        # Minimum magnitude threshold scaled by sensitivity
        rel_thresh = float(np.clip(0.32 - 0.22 * sens, 0.08, 0.35))
        events: list[NoteEvent] = []

        for idx, s_frame in enumerate(onset_list):
            e_frame = onset_list[idx + 1] if idx + 1 < len(onset_list) else n_frames
            if e_frame - s_frame < 2:
                continue
            body_end = min(e_frame, s_frame + 12)
            # Emphasize attack + early sustain
            spec = np.mean(C[:, s_frame:body_end], axis=1) * 0.65 + np.max(C[:, s_frame:body_end], axis=1) * 0.35
            seg_max = float(np.max(spec))
            if seg_max < rel_thresh * global_max * 0.45:
                continue

            min_height = max(seg_max * rel_thresh, global_max * rel_thresh * 0.35)
            peaks, _ = scipy.signal.find_peaks(spec, height=min_height, distance=2, prominence=min_height * 0.35)
            if peaks.size == 0:
                best_bin = int(np.argmax(spec))
                if spec[best_bin] >= min_height:
                    peaks = np.array([best_bin])

            # Sort bins low->high and suppress strong harmonic overtones (+12, +19, +24, +28)
            sorted_bins = sorted(int(b) for b in peaks)
            accepted: list[tuple[int, float]] = []
            for b in sorted_bins:
                mag = float(spec[b])
                is_harmonic = False
                for fund_b, fund_mag in accepted:
                    diff = b - fund_b
                    if diff in (12, 19, 24, 28) and mag < 0.72 * fund_mag:
                        is_harmonic = True
                        break
                if not is_harmonic:
                    accepted.append((b, mag))

            # Keep top 4 by amplitude
            accepted.sort(key=lambda x: -x[1])
            accepted = accepted[:4]

            st = float(frame_times[s_frame])
            et = float(frame_times[min(e_frame, n_frames - 1)])
            et = max(st + 0.08, et)
            for b, mag in accepted:
                conf = float(np.clip(mag / global_max, 0.15, 0.98))
                events.append(
                    NoteEvent(
                        start_time=round(st, 4),
                        end_time=round(et, 4),
                        midi=DSP_MIN_MIDI + b,
                        confidence=round(conf, 3),
                        voice="auto",
                    )
                )

        # 3. pYIN lead melody tracking to recover lyrical single-line notes & mark melody voice
        try:
            f0, voiced_flag, voiced_prob = librosa.pyin(
                y_harm,
                fmin=float(librosa.midi_to_hz(36)),
                fmax=float(librosa.midi_to_hz(92)),
                sr=sr,
                hop_length=DSP_HOP,
            )
            pyin_notes = self._pyin_to_notes(f0, voiced_flag, voiced_prob, frame_times, duration)
            events = self._merge_with_pyin(events, pyin_notes)
        except Exception:
            pass

        events.sort(key=lambda n: (n.start_time, -n.midi))
        return events

    def _pyin_to_notes(
        self,
        f0: np.ndarray,
        voiced_flag: np.ndarray,
        voiced_prob: np.ndarray,
        frame_times: np.ndarray,
        duration: float,
    ) -> list[NoteEvent]:
        notes: list[NoteEvent] = []
        n = len(f0)
        cur_midi: Optional[int] = None
        cur_start = 0
        probs: list[float] = []

        def flush(end_idx: int) -> None:
            if cur_midi is None or end_idx - cur_start < 3:
                return
            st = float(frame_times[cur_start])
            et = float(frame_times[min(end_idx, len(frame_times) - 1)])
            if et - st < 0.06:
                return
            conf = float(np.mean(probs)) if probs else 0.7
            if conf < 0.25:
                return
            notes.append(
                NoteEvent(
                    start_time=round(st, 4),
                    end_time=round(min(duration, et), 4),
                    midi=cur_midi,
                    confidence=round(min(0.96, conf), 3),
                    voice="melody",
                )
            )

        for i in range(n):
            is_v = bool(voiced_flag[i]) and np.isfinite(f0[i]) and f0[i] > 0
            if not is_v:
                flush(i)
                cur_midi = None
                probs = []
                continue
            midi = int(np.round(librosa.hz_to_midi(float(f0[i]))))
            p = float(voiced_prob[i]) if np.isfinite(voiced_prob[i]) else 0.6
            if cur_midi is None:
                cur_midi = midi
                cur_start = i
                probs = [p]
            elif abs(midi - cur_midi) <= 0:
                probs.append(p)
            else:
                flush(i)
                cur_midi = midi
                cur_start = i
                probs = [p]
        flush(n - 1)
        return notes

    def _merge_with_pyin(self, cqt_notes: list[NoteEvent], pyin_notes: list[NoteEvent]) -> list[NoteEvent]:
        merged = list(cqt_notes)
        for pn in pyin_notes:
            matched = False
            for cn in merged:
                if abs(cn.start_time - pn.start_time) < 0.08 and cn.midi == pn.midi:
                    cn.voice = "melody"
                    cn.confidence = round(max(cn.confidence, pn.confidence), 3)
                    matched = True
                    break
            if not matched and pn.confidence >= 0.55:
                merged.append(pn)
        return merged


def merge_hybrid_notes(ai_notes: list[NoteEvent], dsp_notes: list[NoteEvent]) -> list[NoteEvent]:
    """Enrich AI Basic Pitch polyphonic notes with DSP pYIN melody salience and fill missed quiet notes."""
    out = [n.model_copy() for n in ai_notes]
    for dn in dsp_notes:
        matched = False
        for an in out:
            if abs(an.start_time - dn.start_time) < 0.08 and an.midi == dn.midi:
                if dn.voice == "melody":
                    an.voice = "melody"
                an.confidence = round(min(0.99, max(an.confidence, 0.7 * an.confidence + 0.3 * dn.confidence)), 3)
                matched = True
                break
        if not matched and dn.voice == "melody" and dn.confidence >= 0.72:
            out.append(dn.model_copy())
    out.sort(key=lambda n: (n.start_time, -n.midi))
    return out
