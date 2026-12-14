/**
 * Waveform Canvas Renderer & Trim Visualizer
 */

export function extractPeaksFromAudioBuffer(audioBuffer, numBars = 120) {
  const ch = audioBuffer.getChannelData(0);
  const n = ch.length;
  const peaks = new Array(numBars).fill(0);
  if (n === 0) return peaks;
  const step = n / numBars;
  let globalMax = 1e-6;
  for (let i = 0; i < numBars; i++) {
    const start = Math.floor(i * step);
    const end = Math.min(n, Math.floor((i + 1) * step));
    let mx = 0;
    for (let j = start; j < end; j++) {
      const a = Math.abs(ch[j]);
      if (a > mx) mx = a;
    }
    peaks[i] = mx;
    if (mx > globalMax) globalMax = mx;
  }
  return peaks.map((p) => p / globalMax);
}

export function drawWaveform(canvas, peaks, duration, trimStart, trimEnd, playheadSec = -1) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 600;
  const cssH = canvas.clientHeight || 76;
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);

  const safeDur = Math.max(0.1, duration || 1);
  const startRatio = Math.max(0, Math.min(1, trimStart / safeDur));
  const endRatio = Math.max(startRatio, Math.min(1, trimEnd / safeDur));

  // Highlight selected trim region
  const x0 = startRatio * cssW;
  const x1 = endRatio * cssW;
  ctx.fillStyle = "rgba(43, 110, 92, 0.09)";
  ctx.fillRect(x0, 0, Math.max(2, x1 - x0), cssH);

  const bars = peaks && peaks.length ? peaks : new Array(100).fill(0.35);
  const gap = cssW / bars.length;
  const barW = Math.max(1.5, gap * 0.62);
  const midY = cssH / 2;

  for (let i = 0; i < bars.length; i++) {
    const ratio = (i + 0.5) / bars.length;
    const inRange = ratio >= startRatio && ratio <= endRatio;
    const amp = Math.max(0.06, bars[i]);
    const h = amp * (cssH * 0.78);
    const x = i * gap + (gap - barW) * 0.5;
    ctx.fillStyle = inRange ? "#2B6E5C" : "#C9C0B0";
    ctx.fillRect(x, midY - h * 0.5, barW, h);
  }

  // Trim boundary lines
  ctx.strokeStyle = "#C2572A";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(x0, 0);
  ctx.lineTo(x0, cssH);
  ctx.moveTo(x1, 0);
  ctx.lineTo(x1, cssH);
  ctx.stroke();

  // Playhead cursor
  if (playheadSec >= 0 && playheadSec <= safeDur) {
    const px = (playheadSec / safeDur) * cssW;
    ctx.strokeStyle = "#1E1B18";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, cssH);
    ctx.stroke();
  }
  ctx.restore();
}
