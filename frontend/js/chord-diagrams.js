/**
 * Pure SVG Chord Box Diagram Renderer (6-string Guitar & 4-string Ukulele)
 */

const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  if (text !== null) el.textContent = text;
  return el;
}

export function createChordDiagramSVG(diagram) {
  const numStrings = diagram.frets.length; // 6 for guitar, 4 for ukulele
  const numFrets = 4;
  const colStep = numStrings === 4 ? 17 : 13;
  const rowStep = 14;
  const leftPad = 18;
  const topPad = 34;
  const gridW = (numStrings - 1) * colStep;
  const gridH = numFrets * rowStep;
  const width = leftPad + gridW + 16;
  const height = topPad + gridH + 14;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${width} ${height}`,
    width: width,
    height: height,
    class: "chord-svg",
    "aria-label": `${diagram.name} 和弦指法图`,
  });

  // Title (shape name)
  svg.appendChild(
    svgEl(
      "text",
      {
        x: leftPad + gridW / 2,
        y: 14,
        "text-anchor": "middle",
        fill: "#1E1B18",
        "font-size": "13",
        "font-weight": "700",
        "font-family": "inherit",
      },
      diagram.name
    )
  );

  // Base fret offset indicator
  const baseFret = diagram.base_fret || 1;
  if (baseFret > 1) {
    svg.appendChild(
      svgEl(
        "text",
        {
          x: leftPad - 5,
          y: topPad + rowStep * 0.75,
          "text-anchor": "end",
          fill: "#6B6358",
          "font-size": "10",
          "font-weight": "700",
        },
        `${baseFret}fr`
      )
    );
  } else {
    // Thick nut line
    svg.appendChild(
      svgEl("line", {
        x1: leftPad,
        y1: topPad,
        x2: leftPad + gridW,
        y2: topPad,
        stroke: "#1E1B18",
        "stroke-width": "3",
      })
    );
  }

  // Fret horizontal lines
  for (let r = 0; r <= numFrets; r++) {
    const y = topPad + r * rowStep;
    svg.appendChild(
      svgEl("line", {
        x1: leftPad,
        y1: y,
        x2: leftPad + gridW,
        y2: y,
        stroke: "#9C9283",
        "stroke-width": r === 0 && baseFret <= 1 ? "1.5" : "1",
      })
    );
  }

  // String vertical lines
  for (let s = 0; s < numStrings; s++) {
    const x = leftPad + s * colStep;
    svg.appendChild(
      svgEl("line", {
        x1: x,
        y1: topPad,
        x2: x,
        y2: topPad + gridH,
        stroke: "#6B6358",
        "stroke-width": "1.1",
      })
    );
  }

  // Barre bar if present
  if (diagram.barre && diagram.barre.fret >= baseFret) {
    const relFret = diagram.barre.fret - baseFret + 1;
    if (relFret >= 1 && relFret <= numFrets) {
      const x1 = leftPad + diagram.barre.from_string * colStep - 3;
      const x2 = leftPad + diagram.barre.to_string * colStep + 3;
      const y = topPad + (relFret - 0.5) * rowStep;
      svg.appendChild(
        svgEl("rect", {
          x: x1,
          y: y - 4.5,
          width: Math.max(8, x2 - x1),
          height: 9,
          rx: 4.5,
          fill: "#1E1B18",
        })
      );
    }
  }

  // Open / Muted / Fretted markers
  for (let s = 0; s < numStrings; s++) {
    const fret = diagram.frets[s];
    const finger = diagram.fingers?.[s] || 0;
    const x = leftPad + s * colStep;

    if (fret < 0) {
      svg.appendChild(
        svgEl(
          "text",
          {
            x,
            y: topPad - 5,
            "text-anchor": "middle",
            fill: "#8A8072",
            "font-size": "10",
            "font-weight": "700",
          },
          "×"
        )
      );
    } else if (fret === 0) {
      svg.appendChild(
        svgEl("circle", {
          cx: x,
          cy: topPad - 8,
          r: 3.1,
          fill: "none",
          stroke: "#2B6E5C",
          "stroke-width": "1.4",
        })
      );
    } else {
      const relFret = fret - baseFret + 1;
      if (relFret >= 1 && relFret <= numFrets) {
        const y = topPad + (relFret - 0.5) * rowStep;
        svg.appendChild(
          svgEl("circle", {
            cx: x,
            cy: y,
            r: 5.2,
            fill: "#1E1B18",
          })
        );
        if (finger > 0) {
          svg.appendChild(
            svgEl(
              "text",
              {
                x,
                y: y + 3.1,
                "text-anchor": "middle",
                fill: "#FFFDF8",
                "font-size": "8",
                "font-weight": "700",
              },
              String(finger)
            )
          );
        }
      }
    }
  }

  return svg;
}
