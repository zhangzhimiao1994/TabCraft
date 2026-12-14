from __future__ import annotations

import io
import xml.etree.ElementTree as ET
from typing import Optional

import mido

from backend.instruments import INSTRUMENTS, NOTE_NAMES_SHARP
from backend.models import ArrangementResult, TabNote


def format_ascii_tab(arr: ArrangementResult, title: str = "弦谱工坊 TabCraft") -> str:
    """Render an ArrangementResult into clean, fixed-width aligned ASCII TAB / Jianpu."""
    lines: list[str] = [
        f"====================================================================",
        f"  {title}",
        f"  乐器: {arr.instrument_name}  |  调弦: {arr.tuning_name}",
        f"  调式: {arr.key}  |  速度: {arr.bpm} BPM  |  变调夹: Capo {arr.capo}  |  难度: {arr.difficulty.label}",
        f"====================================================================",
    ]

    if arr.unique_chords:
        chord_summary = "  ".join(
            f"{c.name}: " + "".join("x" if f < 0 else str(f) for f in c.frets)
            for c in arr.unique_chords
        )
        lines.append(f"常用和弦指法: {chord_summary}")
        lines.append("")

    if not arr.measures:
        lines.append("(未检测到有效音符)")
        return "\n".join(lines)

    steps_per_m = arr.steps_per_measure
    cell_w = 3  # Fixed 3 chars per rhythmic step -> keeps 2-digit frets aligned

    if arr.instrument in ("kalimba", "jianpu"):
        # Bar-by-bar numbered notation / kalimba tine formatting
        bars_per_row = 4
        for row_start in range(0, len(arr.measures), bars_per_row):
            chunk = arr.measures[row_start : row_start + bars_per_row]
            chord_hdr = ""
            body_row = ""
            for m in chunk:
                c_label = m.chords[0].display_chord if m.chords else ""
                step_tokens: list[str] = []
                by_step: dict[int, list[TabNote]] = {}
                for ev in m.events:
                    by_step.setdefault(ev.step % steps_per_m, []).append(ev)
                for s in range(steps_per_m):
                    evs = by_step.get(s, [])
                    if not evs:
                        step_tokens.append("-")
                    elif len(evs) == 1:
                        ev = evs[0]
                        if arr.instrument == "kalimba" and ev.kalimba_tine:
                            step_tokens.append(f"{ev.jianpu}({ev.kalimba_tine['hand']})")
                        else:
                            step_tokens.append(ev.jianpu)
                    else:
                        joined = "/".join(e.jianpu for e in evs[:2])
                        step_tokens.append(f"[{joined}]")
                bar_str = f" {' '.join(step_tokens)} |"
                body_row += bar_str
                chord_hdr += f" {c_label:<{max(1, len(bar_str) - 1)}}"
            lines.append(f"[{row_start + 1:>2}] {chord_hdr}")
            lines.append(f"    |{body_row}")
            lines.append("")
        return "\n".join(lines)

    # Fretted TAB (6-string guitar, 4-string ukulele / bass)
    num_strings = len(arr.string_names)
    bars_per_row = 4
    label_w = max((len(s) for s in arr.string_names), default=1)

    for row_start in range(0, len(arr.measures), bars_per_row):
        chunk = arr.measures[row_start : row_start + bars_per_row]
        chord_line = " " * (label_w + 2)
        string_rows = [f"{arr.string_names[s]:<{label_w}} |" for s in range(num_strings)]

        for m in chunk:
            m_width = steps_per_m * cell_w + 1  # +1 for trailing '|'
            # Build chord annotation row above this measure
            m_chord_chars = [" "] * m_width
            m_tag = f"[{m.index + 1}]"
            for ci, ch in enumerate(m_tag):
                if ci < m_width:
                    m_chord_chars[ci] = ch
            for ce in m.chords:
                pos = min(m_width - len(ce.display_chord) - 1, max(len(m_tag) + 1, int(round((ce.beat - 1.0) * (steps_per_m / 4.0) * cell_w))))
                for ci, ch in enumerate(ce.display_chord):
                    if 0 <= pos + ci < m_width:
                        m_chord_chars[pos + ci] = ch
            chord_line += "".join(m_chord_chars)

            by_step_str: dict[tuple[int, int], int] = {}
            for ev in m.events:
                if 0 <= ev.string < num_strings and ev.fret >= 0:
                    by_step_str[(ev.step % steps_per_m, ev.string)] = ev.fret

            for s_idx in range(num_strings):
                cells = []
                for step_i in range(steps_per_m):
                    f = by_step_str.get((step_i, s_idx))
                    if f is None:
                        cells.append("-" * cell_w)
                    else:
                        f_str = str(f)
                        cells.append(f"{f_str:-<{cell_w}}")
                string_rows[s_idx] += "".join(cells) + "|"

        lines.append(chord_line.rstrip())
        lines.extend(string_rows)
        lines.append("")

    return "\n".join(lines)


def export_midi(arr: ArrangementResult) -> bytes:
    """Export ArrangementResult to a Standard MIDI File (.mid)."""
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    spec = INSTRUMENTS.get(arr.instrument, INSTRUMENTS["guitar"])
    track.append(mido.MetaMessage("track_name", name=f"TabCraft {arr.instrument}", time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(max(30.0, arr.bpm)), time=0))
    track.append(mido.Message("program_change", program=spec.midi_program, channel=0, time=0))

    steps_per_beat = arr.steps_per_measure // 4
    ticks_per_step = 480 // max(1, steps_per_beat)

    midi_events: list[tuple[int, int, int, int]] = []  # (tick, order, msg_type_flag, midi, vel)
    # order: 0 for note_off, 1 for note_on so simultaneous off precedes on
    raw_msgs: list[tuple[int, int, str, int, int]] = []
    for m in arr.measures:
        for ev in m.events:
            start_tick = max(0, ev.step * ticks_per_step)
            dur_ticks = max(ticks_per_step // 2, ev.duration_steps * ticks_per_step)
            vel = int(min(127, max(45, round(ev.confidence * 105))))
            pitch = int(min(127, max(0, ev.midi)))
            raw_msgs.append((start_tick, 1, "note_on", pitch, vel))
            raw_msgs.append((start_tick + dur_ticks, 0, "note_off", pitch, 0))

    raw_msgs.sort(key=lambda x: (x[0], x[1], x[3]))
    last_tick = 0
    for tick, _, mtype, pitch, vel in raw_msgs:
        delta = max(0, tick - last_tick)
        last_tick = tick
        track.append(mido.Message(mtype, note=pitch, velocity=vel, channel=0, time=delta))

    track.append(mido.MetaMessage("end_of_track", time=0))
    buf = io.BytesIO()
    mid.save(file=buf)
    return buf.getvalue()


def _midi_to_xml_pitch(midi: int) -> tuple[str, int, int]:
    """Convert MIDI integer to (step_letter, alter, octave) for MusicXML."""
    pc = int(midi) % 12
    octave = (int(midi) // 12) - 1
    name = NOTE_NAMES_SHARP[pc]
    if len(name) == 2:
        return name[0], 1, octave
    return name, 0, octave


def export_musicxml(arr: ArrangementResult, title: str = "弦谱工坊 TabCraft") -> str:
    """Export ArrangementResult to valid MusicXML 3.1 (<score-partwise>) with TAB string/fret notations."""
    root = ET.Element("score-partwise", version="3.1")
    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = title

    part_list = ET.SubElement(root, "part-list")
    score_part = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(score_part, "part-name").text = arr.instrument_name

    part = ET.SubElement(root, "part", id="P1")
    spec = INSTRUMENTS.get(arr.instrument, INSTRUMENTS["guitar"])

    divisions = 4  # 4 divisions per quarter note -> 16 per 4/4 measure
    steps_per_measure = arr.steps_per_measure
    div_per_step = (divisions * 4) // max(1, steps_per_measure)  # 2 for 1/8, 1 for 1/16

    for m_idx, m in enumerate(arr.measures):
        measure_el = ET.SubElement(part, "measure", number=str(m_idx + 1))

        if m_idx == 0:
            attrs = ET.SubElement(measure_el, "attributes")
            ET.SubElement(attrs, "divisions").text = str(divisions)
            key_el = ET.SubElement(attrs, "key")
            ET.SubElement(key_el, "fifths").text = "0"
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = "4"
            ET.SubElement(time_el, "beat-type").text = "4"

            clef = ET.SubElement(attrs, "clef")
            if spec.is_fretted and arr.string_open_midis:
                ET.SubElement(clef, "sign").text = "TAB"
                ET.SubElement(clef, "line").text = "5"
                staff_det = ET.SubElement(attrs, "staff-details")
                n_str = len(arr.string_open_midis)
                ET.SubElement(staff_det, "staff-lines").text = str(n_str)
                # MusicXML staff-tuning line=1 is bottom (lowest) string, line=N is top string
                # arr.string_open_midis is top-to-bottom (0=highest, N-1=lowest)
                for line_num in range(1, n_str + 1):
                    src_idx = n_str - line_num
                    # Uncapo open tuning for staff-tuning definition
                    raw_open = arr.string_open_midis[src_idx] - arr.capo
                    step_l, alter_v, oct_v = _midi_to_xml_pitch(raw_open)
                    st_el = ET.SubElement(staff_det, "staff-tuning", line=str(line_num))
                    ET.SubElement(st_el, "tuning-step").text = step_l
                    if alter_v:
                        ET.SubElement(st_el, "tuning-alter").text = str(alter_v)
                    ET.SubElement(st_el, "tuning-octave").text = str(oct_v)
                if arr.capo > 0:
                    ET.SubElement(staff_det, "capo").text = str(arr.capo)
            else:
                ET.SubElement(clef, "sign").text = "G"
                ET.SubElement(clef, "line").text = "2"

            direction = ET.SubElement(measure_el, "direction", placement="above")
            dir_type = ET.SubElement(direction, "direction-type")
            met = ET.SubElement(dir_type, "metronome")
            ET.SubElement(met, "beat-unit").text = "quarter"
            ET.SubElement(met, "per-minute").text = str(int(round(arr.bpm)))
            ET.SubElement(direction, "sound", tempo=str(round(arr.bpm, 1)))

        # Group events and chords by local step
        by_step: dict[int, list[TabNote]] = {}
        for ev in m.events:
            local_s = ev.step % steps_per_measure
            by_step.setdefault(local_s, []).append(ev)

        chords_by_step: dict[int, str] = {}
        for ce in m.chords:
            c_local = max(0, min(steps_per_measure - 1, int(round((ce.beat - 1.0) * (steps_per_measure / 4.0)))))
            chords_by_step[c_local] = ce.display_chord

        def emit_rest(dur_divs: int) -> None:
            if dur_divs <= 0:
                return
            r_el = ET.SubElement(measure_el, "note")
            ET.SubElement(r_el, "rest")
            ET.SubElement(r_el, "duration").text = str(dur_divs)
            ET.SubElement(r_el, "type").text = _divs_to_note_type(dur_divs)

        # Walk through steps cleanly so total measure duration == 16 divisions
        cur_step = 0
        while cur_step < steps_per_measure:
            if cur_step in chords_by_step:
                cname = chords_by_step[cur_step]
                harm = ET.SubElement(measure_el, "harmony")
                root_el = ET.SubElement(harm, "root")
                root_s = cname[0]
                ET.SubElement(root_el, "root-step").text = root_s
                if len(cname) > 1 and cname[1] in ("#", "b"):
                    ET.SubElement(root_el, "root-alter").text = "1" if cname[1] == "#" else "-1"
                    qual_part = cname[2:]
                else:
                    qual_part = cname[1:]
                kind_map = {
                    "": "major",
                    "m": "minor",
                    "7": "dominant",
                    "m7": "minor-seventh",
                    "maj7": "major-seventh",
                }
                ET.SubElement(harm, "kind", text=qual_part).text = kind_map.get(qual_part, "major")

            evs = by_step.get(cur_step)
            if not evs:
                # Find next occupied step or end of measure
                nxt = cur_step + 1
                while nxt < steps_per_measure and nxt not in by_step and nxt not in chords_by_step:
                    nxt += 1
                emit_rest((nxt - cur_step) * div_per_step)
                cur_step = nxt
                continue

            # Compute safe step duration until next event or end of measure
            nxt_ev_step = cur_step + 1
            while nxt_ev_step < steps_per_measure and nxt_ev_step not in by_step:
                nxt_ev_step += 1
            max_avail_steps = nxt_ev_step - cur_step
            raw_dur_steps = max(1, min(max_avail_steps, max(e.duration_steps for e in evs)))
            dur_divs = raw_dur_steps * div_per_step

            for idx, ev in enumerate(evs):
                note_el = ET.SubElement(measure_el, "note")
                if idx > 0:
                    ET.SubElement(note_el, "chord")
                step_l, alter_v, oct_v = _midi_to_xml_pitch(ev.midi)
                pitch_el = ET.SubElement(note_el, "pitch")
                ET.SubElement(pitch_el, "step").text = step_l
                if alter_v:
                    ET.SubElement(pitch_el, "alter").text = str(alter_v)
                ET.SubElement(pitch_el, "octave").text = str(oct_v)
                ET.SubElement(note_el, "duration").text = str(dur_divs)
                ET.SubElement(note_el, "type").text = _divs_to_note_type(dur_divs)

                if spec.is_fretted and ev.string >= 0 and ev.fret >= 0:
                    nots = ET.SubElement(note_el, "notations")
                    tech = ET.SubElement(nots, "technical")
                    ET.SubElement(tech, "string").text = str(ev.string + 1)
                    ET.SubElement(tech, "fret").text = str(ev.fret)

            cur_step += raw_dur_steps

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")


def _divs_to_note_type(divs: int) -> str:
    if divs >= 16:
        return "whole"
    if divs >= 8:
        return "half"
    if divs >= 4:
        return "quarter"
    if divs >= 2:
        return "eighth"
    return "16th"
