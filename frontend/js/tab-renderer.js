/**
 * Interactive Multi-Instrument Score Renderer (SVG TAB, Kalimba 17-Key, Jianpu, Chord Sheet)
 */

const SVG_NS = "http://www.w3.org/2000/svg";

const KALIMBA_LAYOUT = [
  { index: -8, midi: 86, label: "2°°", note: "D6", hand: "L", len: 64 },
  { index: -7, midi: 83, label: "7°",  note: "B5", hand: "L", len: 70 },
  { index: -6, midi: 79, label: "5°",  note: "G5", hand: "L", len: 76 },
  { index: -5, midi: 76, label: "3°",  note: "E5", hand: "L", len: 82 },
  { index: -4, midi: 72, label: "1°",  note: "C5", hand: "L", len: 88 },
  { index: -3, midi: 69, label: "6",   note: "A4", hand: "L", len: 94 },
  { index: -2, midi: 65, label: "4",   note: "F4", hand: "L", len: 100 },
  { index: -1, midi: 62, label: "2",   note: "D4", hand: "L", len: 106 },
  { index:  0, midi: 60, label: "1",   note: "C4", hand: "R", len: 112 },
  { index:  1, midi: 64, label: "3",   note: "E4", hand: "R", len: 106 },
  { index:  2, midi: 67, label: "5",   note: "G4", hand: "R", len: 100 },
  { index:  3, midi: 71, label: "7",   note: "B4", hand: "R", len: 94 },
  { index:  4, midi: 74, label: "2°",  note: "D5", hand: "R", len: 88 },
  { index:  5, midi: 77, label: "4°",  note: "F5", hand: "R", len: 82 },
  { index:  6, midi: 81, label: "6°",  note: "A5", hand: "R", len: 76 },
  { index:  7, midi: 84, label: "1°°", note: "C6", hand: "R", len: 70 },
  { index:  8, midi: 88, label: "3°°", note: "E6", hand: "R", len: 64 },
];

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  if (text !== null) el.textContent = text;
  return el;
}

function voiceColor(voice) {
  if (voice === "bass") return "#2B6E5C";
  if (voice === "harmony" || voice === "strum") return "#C2572A";
  return "#1E1B18";
}

export class ScoreRenderer {
  constructor({ svgContainer, chordSheetContainer, onNoteClick, onSeek, onAuditionMidi }) {
    this.svgContainer = svgContainer;
    this.chordSheetContainer = chordSheetContainer;
    this.onNoteClick = onNoteClick;
    this.onSeek = onSeek;
    this.onAuditionMidi = onAuditionMidi;

    this.arrangement = null;
    this.systemPlayheads = [];
    this.noteNodeMap = new Map();       // noteId -> { el, start_time, end_time, midi }
    this.kalimbaTineMap = new Map();    // midi -> svg <g>
    this.jianpuCellMap = [];            // { el, start_time, end_time }
    this.chordMeasureCards = [];        // { el, start_time, end_time }
    this.selectedNoteId = null;
  }

  getBarsPerRow() {
    const w = this.svgContainer.clientWidth || window.innerWidth || 1000;
    if (w >= 860) return 4;
    if (w >= 520) return 2;
    return 1;
  }

  render(arrangement) {
    this.arrangement = arrangement;
    this.systemPlayheads = [];
    this.noteNodeMap.clear();
    this.kalimbaTineMap.clear();
    this.jianpuCellMap = [];
    this.chordMeasureCards = [];

    this.svgContainer.innerHTML = "";
    if (!arrangement || !arrangement.measures?.length) {
      this.svgContainer.innerHTML = `<p style="color:var(--ink-muted)">未检测到有效音符，请在右上角「微调」中提高识别灵敏度。</p>`;
      return;
    }

    if (arrangement.instrument === "kalimba") {
      this._renderKalimba(arrangement);
    } else if (arrangement.instrument === "jianpu") {
      this._renderJianpu(arrangement);
    } else {
      this._renderFrettedTab(arrangement);
    }
    this._renderChordSheet(arrangement);
  }

  _renderFrettedTab(arr) {
    const numStrings = arr.string_names.length;
    const barsPerRow = this.getBarsPerRow();
    const stepsPerM = arr.steps_per_measure;
    const stringGap = 22;
    const leftPad = 42;
    const rightPad = 14;
    const topPad = 42;
    const bottomPad = 32;
    const staffH = (numStrings - 1) * stringGap;
    const svgH = topPad + staffH + bottomPad;

    // Responsive logical width
    const measureW = barsPerRow === 1 ? 330 : barsPerRow === 2 ? 320 : 265;
    const totalW = leftPad + barsPerRow * measureW + rightPad;

    for (let rowStart = 0; rowStart < arr.measures.length; rowStart += barsPerRow) {
      const rowMeasures = arr.measures.slice(rowStart, rowStart + barsPerRow);
      const rowW = leftPad + rowMeasures.length * measureW + rightPad;
      const svg = svgEl("svg", {
        viewBox: `0 0 ${totalW} ${svgH}`,
        class: "tab-system-svg",
      });

      // Left tuning labels & opening barline
      for (let s = 0; s < numStrings; s++) {
        const y = topPad + s * stringGap;
        svg.appendChild(
          svgEl(
            "text",
            {
              x: leftPad - 12,
              y: y + 4,
              "text-anchor": "end",
              fill: "#433D35",
              "font-size": "12",
              "font-weight": "700",
              "font-family": "var(--font-mono)",
            },
            arr.string_names[s]
          )
        );
        svg.appendChild(
          svgEl("line", {
            x1: leftPad,
            y1: y,
            x2: rowW - rightPad,
            y2: y,
            stroke: "#B9AF9F",
            "stroke-width": "1.1",
          })
        );
      }

      // Opening thick barline
      svg.appendChild(
        svgEl("line", {
          x1: leftPad,
          y1: topPad,
          x2: leftPad,
          y2: topPad + staffH,
          stroke: "#1E1B18",
          "stroke-width": "2",
        })
      );

      const rowMeasureRects = [];

      rowMeasures.forEach((m, colIdx) => {
        const mx0 = leftPad + colIdx * measureW;
        const mx1 = mx0 + measureW;
        const stepW = (measureW - 18) / stepsPerM;
        const contentX0 = mx0 + 12;

        // Clickable measure background for seek
        const bgRect = svgEl("rect", {
          x: mx0,
          y: topPad - 18,
          width: measureW,
          height: staffH + 36,
          fill: "transparent",
          style: "cursor: pointer",
        });
        bgRect.addEventListener("click", (e) => {
          const rect = svg.getBoundingClientRect();
          const scaleX = totalW / rect.width;
          const clickX = (e.clientX - rect.left) * scaleX;
          const frac = Math.max(0, Math.min(1, (clickX - mx0) / measureW));
          const targetTime = m.start_time + frac * Math.max(0.1, m.end_time - m.start_time);
          this.onSeek?.(targetTime);
        });
        svg.appendChild(bgRect);

        // Measure number
        svg.appendChild(
          svgEl(
            "text",
            {
              x: mx0 + 4,
              y: topPad - 22,
              fill: "#8A8072",
              "font-size": "10.5",
              "font-family": "var(--font-mono)",
            },
            String(m.index + 1)
          )
        );

        // Beat faint tick guides
        for (let b = 1; b < 4; b++) {
          const bx = contentX0 + b * (stepsPerM / 4) * stepW;
          svg.appendChild(
            svgEl("line", {
              x1: bx,
              y1: topPad,
              x2: bx,
              y2: topPad + staffH,
              stroke: "#EFEAE0",
              "stroke-width": "1",
              "stroke-dasharray": "2,3",
            })
          );
        }

        // Right barline
        const isLast = m.index === arr.measures.length - 1;
        svg.appendChild(
          svgEl("line", {
            x1: mx1,
            y1: topPad,
            x2: mx1,
            y2: topPad + staffH,
            stroke: "#1E1B18",
            "stroke-width": isLast ? "2.6" : "1.25",
          })
        );

        // Chords above measure
        for (const ce of m.chords) {
          const cStep = (ce.beat - 1.0) * (stepsPerM / 4);
          const cx = contentX0 + cStep * stepW;
          svg.appendChild(
            svgEl(
              "text",
              {
                x: cx,
                y: topPad - 13,
                fill: "#C2572A",
                "font-size": "13",
                "font-weight": "700",
                "font-family": "var(--font-sans)",
              },
              ce.display_chord
            )
          );
        }

        // Group notes by local step to draw stems
        const stepsSeen = new Set();
        for (const ev of m.events) {
          if (ev.string < 0 || ev.string >= numStrings || ev.fret < 0) continue;
          const localStep = ev.step % stepsPerM;
          const nx = contentX0 + (localStep + 0.35) * stepW;
          const ny = topPad + ev.string * stringGap;

          if (!stepsSeen.has(localStep)) {
            stepsSeen.add(localStep);
            const stemY0 = topPad + staffH + 5;
            const stemY1 = stemY0 + (ev.duration_steps >= stepsPerM / 4 ? 14 : 11);
            svg.appendChild(
              svgEl("line", {
                x1: nx,
                y1: stemY0,
                x2: nx,
                y2: stemY1,
                stroke: "#6B6358",
                "stroke-width": "1.2",
              })
            );
            // Flag / half-beam hint for short notes (1/8 or 1/16)
            if (ev.duration_steps <= 1) {
              svg.appendChild(
                svgEl("line", {
                  x1: nx,
                  y1: stemY1,
                  x2: nx + Math.min(10, stepW * 0.55),
                  y2: stemY1 - 2.5,
                  stroke: "#6B6358",
                  "stroke-width": "1.6",
                })
              );
            }
          }

          const g = svgEl("g", {
            class: `tab-note-group ${this.selectedNoteId === ev.id ? "is-selected" : ""}`,
            "data-note-id": ev.id,
          });
          const fStr = String(ev.fret);
          const pillW = fStr.length > 1 ? 19 : 15;
          const pillH = 16;
          const vCol = voiceColor(ev.voice);

          g.appendChild(
            svgEl("rect", {
              class: "tab-note-bg",
              x: nx - pillW / 2,
              y: ny - pillH / 2,
              width: pillW,
              height: pillH,
              rx: 4,
              fill: "#FFFDF8",
              stroke: ev.voice === "melody" ? "transparent" : vCol,
              "stroke-width": ev.voice === "melody" ? "0" : "0.9",
            })
          );
          g.appendChild(
            svgEl(
              "text",
              {
                class: "tab-note-text",
                x: nx,
                y: ny + 4,
                "text-anchor": "middle",
                fill: vCol,
                "font-size": "12",
                "font-weight": "700",
                "font-family": "var(--font-mono)",
              },
              fStr
            )
          );

          g.addEventListener("click", (e) => {
            e.stopPropagation();
            this.selectedNoteId = ev.id;
            this._refreshSelectedClasses();
            this.onNoteClick?.(ev, e);
          });

          svg.appendChild(g);
          this.noteNodeMap.set(ev.id, {
            el: g,
            start_time: ev.start_time,
            end_time: ev.start_time + Math.max(0.15, ev.duration_sec),
            midi: ev.midi,
          });
        }

        rowMeasureRects.push({
          start_time: m.start_time,
          end_time: m.end_time,
          x0: contentX0,
          x1: mx1 - 6,
        });
      });

      // Playhead line per system
      const playhead = svgEl("line", {
        x1: leftPad,
        y1: topPad - 8,
        x2: leftPad,
        y2: topPad + staffH + 16,
        stroke: "#C2572A",
        "stroke-width": "2",
        opacity: "0",
        "pointer-events": "none",
      });
      svg.appendChild(playhead);

      this.systemPlayheads.push({
        playheadEl: playhead,
        measures: rowMeasureRects,
        minTime: rowMeasures[0].start_time,
        maxTime: rowMeasures[rowMeasures.length - 1].end_time,
      });

      this.svgContainer.appendChild(svg);
    }
  }

  _renderKalimba(arr) {
    // 1. 17-key interactive Kalimba tine deck
    const deck = document.createElement("div");
    deck.className = "kalimba-deck";
    deck.innerHTML = `<div class="kalimba-deck-title">17键 C大调卡林巴拇指琴（播放时实时亮起对应音键 · 点击可单音试听）</div>`;

    const svgW = 760;
    const svgH = 152;
    const svg = svgEl("svg", {
      viewBox: `0 0 ${svgW} ${svgH}`,
      class: "kalimba-tines-svg",
    });

    // Bridge bar
    svg.appendChild(
      svgEl("rect", {
        x: 22,
        y: 10,
        width: svgW - 44,
        height: 12,
        rx: 4,
        fill: "#433D35",
      })
    );

    const tineSpacing = (svgW - 64) / 17;
    const tineW = tineSpacing - 6;

    KALIMBA_LAYOUT.forEach((t, idx) => {
      const x = 32 + idx * tineSpacing + 3;
      const g = svgEl("g", { class: "kalimba-tine-g" });
      g.appendChild(
        svgEl("rect", {
          x,
          y: 22,
          width: tineW,
          height: t.len,
          rx: 5,
          fill: t.index === 0 ? "#EDE4D3" : "#FFFDF8",
          stroke: t.hand === "L" ? "#2B6E5C" : "#C2572A",
          "stroke-width": "1.2",
        })
      );
      g.appendChild(
        svgEl(
          "text",
          {
            x: x + tineW / 2,
            y: 22 + t.len - 22,
            "text-anchor": "middle",
            fill: "#1E1B18",
            "font-size": "12",
            "font-weight": "700",
            "font-family": "var(--font-mono)",
          },
          t.label
        )
      );
      g.appendChild(
        svgEl(
          "text",
          {
            x: x + tineW / 2,
            y: 22 + t.len - 8,
            "text-anchor": "middle",
            fill: "#6B6358",
            "font-size": "9.5",
          },
          t.note
        )
      );
      g.addEventListener("click", () => {
        this.onAuditionMidi?.(t.midi, "kalimba");
      });
      svg.appendChild(g);
      this.kalimbaTineMap.set(t.midi, g);
    });

    deck.appendChild(svg);
    this.svgContainer.appendChild(deck);

    // 2. Measure-by-measure tine notation grid
    this._renderNumberedGrid(arr, true);
  }

  _renderJianpu(arr) {
    this._renderNumberedGrid(arr, false);
  }

  _renderNumberedGrid(arr, isKalimba) {
    const grid = document.createElement("div");
    grid.className = "jianpu-grid";
    const stepsPerM = arr.steps_per_measure;

    for (const m of arr.measures) {
      const card = document.createElement("div");
      card.className = "jianpu-measure";

      const head = document.createElement("div");
      head.className = "jianpu-m-head";
      const chordText = m.chords.map((c) => c.display_chord).join(" / ");
      head.innerHTML = `<span class="mono-readout">第 ${m.index + 1} 小节</span><span class="jianpu-m-chord">${chordText}</span>`;
      card.appendChild(head);

      const row = document.createElement("div");
      row.className = "jianpu-steps";
      row.style.gridTemplateColumns = `repeat(${stepsPerM}, minmax(0, 1fr))`;

      const byStep = new Map();
      for (const ev of m.events) {
        const ls = ev.step % stepsPerM;
        if (!byStep.has(ls)) byStep.set(ls, []);
        byStep.get(ls).push(ev);
      }

      for (let s = 0; s < stepsPerM; s++) {
        const evs = byStep.get(s) || [];
        const cell = document.createElement("button");
        cell.type = "button";
        cell.className = `jianpu-cell ${evs.length === 0 ? "is-rest" : ""}`;
        if (evs.length === 0) {
          cell.textContent = "—";
          cell.disabled = true;
        } else {
          const mainEv = evs[0];
          const label = evs.length > 1 ? evs.map((e) => e.jianpu).slice(0, 2).join("/") : mainEv.jianpu;
          if (isKalimba && mainEv.kalimba_tine) {
            cell.innerHTML = `${label}<span class="hand-badge">${mainEv.kalimba_tine.hand}</span>`;
          } else {
            cell.textContent = label;
          }
          cell.title = evs.map((e) => `${e.note_name} (简谱 ${e.jianpu})`).join(", ");
          cell.addEventListener("click", (e) => {
            this.onNoteClick?.(mainEv, e);
          });
          this.jianpuCellMap.push({
            el: cell,
            start_time: mainEv.start_time,
            end_time: mainEv.start_time + Math.max(0.15, mainEv.duration_sec),
          });
        }
        row.appendChild(cell);
      }
      card.appendChild(row);
      grid.appendChild(card);
    }

    this.svgContainer.appendChild(grid);
  }

  _renderChordSheet(arr) {
    this.chordSheetContainer.innerHTML = "";
    const strumBar = document.createElement("div");
    strumBar.className = "chordsheet-strum-bar";
    strumBar.innerHTML = `
      <strong>推荐扫弦节奏型：</strong>
      <span class="strum-arrows">${(arr.strum_pattern || []).join(" ")}</span>
      <span style="color:var(--ink-muted)">（↓ 向下扫弦 · ↑ 向上扫弦 · — 延音/休止）</span>
    `;
    this.chordSheetContainer.appendChild(strumBar);

    const grid = document.createElement("div");
    grid.className = "chordsheet-grid";
    let activeChord = arr.unique_chords?.[0]?.name || "C";

    for (const m of arr.measures) {
      if (m.chords.length > 0) {
        activeChord = m.chords[0].display_chord;
      }
      const card = document.createElement("div");
      card.className = "cs-measure-card";
      const chordHtml = m.chords.length
        ? m.chords.map((c) => `<span>${c.display_chord}</span>`).join(`<span style="color:var(--ink-muted);font-size:0.9rem">/</span>`)
        : `<span style="color:var(--ink-muted)">(${activeChord})</span>`;

      card.innerHTML = `
        <div class="cs-m-num">第 ${m.index + 1} 小节</div>
        <div class="cs-m-chords">${chordHtml}</div>
        <div class="cs-m-sub">${m.events.length} 个音符事件</div>
      `;
      card.addEventListener("click", () => this.onSeek?.(m.start_time));
      grid.appendChild(card);
      this.chordMeasureCards.push({
        el: card,
        start_time: m.start_time,
        end_time: m.end_time,
      });
    }

    this.chordSheetContainer.appendChild(grid);
  }

  _refreshSelectedClasses() {
    for (const [id, info] of this.noteNodeMap.entries()) {
      info.el.classList.toggle("is-selected", id === this.selectedNoteId);
    }
  }

  updatePlayhead(timeSec, isPlaying) {
    // 1. Move SVG TAB system playheads
    for (const sys of this.systemPlayheads) {
      if (!isPlaying && timeSec <= 0.001) {
        sys.playheadEl.setAttribute("opacity", "0");
        continue;
      }
      let activeM = null;
      for (const mr of sys.measures) {
        if (timeSec >= mr.start_time && timeSec <= mr.end_time) {
          activeM = mr;
          break;
        }
      }
      if (activeM) {
        const span = Math.max(0.05, activeM.end_time - activeM.start_time);
        const frac = Math.max(0, Math.min(1, (timeSec - activeM.start_time) / span));
        const px = activeM.x0 + frac * (activeM.x1 - activeM.x0);
        sys.playheadEl.setAttribute("x1", String(px));
        sys.playheadEl.setAttribute("x2", String(px));
        sys.playheadEl.setAttribute("opacity", "0.9");
      } else {
        sys.playheadEl.setAttribute("opacity", "0");
      }
    }

    // 2. Highlight active SVG notes + kalimba tines
    const activeKalimbaMidis = new Set();
    for (const info of this.noteNodeMap.values()) {
      const hit = isPlaying && timeSec >= info.start_time - 0.03 && timeSec <= info.end_time;
      info.el.classList.toggle("is-playing", hit);
    }

    if (this.arrangement?.instrument === "kalimba" && isPlaying) {
      for (const m of this.arrangement.measures) {
        for (const ev of m.events) {
          if (timeSec >= ev.start_time - 0.03 && timeSec <= ev.start_time + Math.max(0.18, ev.duration_sec)) {
            activeKalimbaMidis.add(ev.midi);
          }
        }
      }
    }
    for (const [midi, g] of this.kalimbaTineMap.entries()) {
      g.classList.toggle("is-active", activeKalimbaMidis.has(midi));
    }

    for (const cell of this.jianpuCellMap) {
      const hit = isPlaying && timeSec >= cell.start_time - 0.03 && timeSec <= cell.end_time;
      cell.el.classList.toggle("is-playing", hit);
    }

    for (const card of this.chordMeasureCards) {
      const hit = (isPlaying || timeSec > 0) && timeSec >= card.start_time && timeSec < card.end_time;
      card.el.classList.toggle("is-playing", hit);
    }
  }
}
