import { PlaybackEngine } from "./audio-synth.js";
import { createChordDiagramSVG } from "./chord-diagrams.js";
import { ScoreRenderer } from "./tab-renderer.js";
import { drawWaveform, extractPeaksFromAudioBuffer } from "./waveform.js";

const $ = (id) => document.getElementById(id);

const STEM_LABELS = {
  guitar: "吉他轨",
  vocals: "人声轨",
  bass: "贝斯轨",
  piano: "钢琴轨",
  accompaniment: "纯伴奏",
  other: "其他轨",
  drums: "鼓组",
  full: "原曲混音",
};

function recommendedStemForInstrument(instId) {
  if (instId === "bass") return "bass";
  if (instId === "kalimba" || instId === "jianpu") return "vocals";
  return "guitar";
}

const state = {
  instruments: [],
  demos: [],
  demucsAvailable: false,
  demucsDevice: "cpu",
  selectedFile: null,
  selectedDemoId: null,
  sourceDuration: 0,
  sourcePeaks: [],
  trimStart: 0,
  trimEnd: 0,
  userPickedStem: false,
  setupConfig: {
    instrument: "guitar",
    mode: "fingerstyle",
    engine: "ai",
    separateStems: false,
    targetStem: "guitar",
  },
  job: null, // TranscribeResponse
  monitorMode: "stem", // "stem" | "full"
  switchingStem: false,
  arrangeParams: {
    instrument: "guitar",
    tuning: "standard",
    mode: "fingerstyle",
    capo: 0,
    transpose: 0,
    quantize: "1/8",
    sensitivity: 0.5,
    max_polyphony: 4,
  },
  activeView: "svg",
  activePopoverNote: null,
  previewAudio: new Audio(),
  previewPlayingId: null,
  previewTimer: null,
};

let toastTimer = null;
function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 2600);
}

function formatTime(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  const whole = Math.floor(rem);
  const tenths = Math.floor((rem - whole) * 10);
  return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${tenths}`;
}

function formatMMSS(sec) {
  const s = Math.max(0, Math.round(Number(sec) || 0));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

function getActiveMonitorUrl(jobData = state.job) {
  if (!jobData) return "";
  if (jobData.stem_separation_used && state.monitorMode === "stem") {
    return jobData.active_audio_url || jobData.audio_url;
  }
  return jobData.audio_url;
}

const scoreRenderer = new ScoreRenderer({
  svgContainer: $("svg-score-container"),
  chordSheetContainer: $("chordsheet-container"),
  onNoteClick: (note, event) => openNotePopover(note, event),
  onSeek: (targetSec) => playback.seek(targetSec),
  onAuditionMidi: (midi, inst) => playback.synth.triggerNote(midi, 0.9, inst),
});

const playback = new PlaybackEngine(
  (timeSec) => {
    const arr = state.job?.arrangement;
    let mIdx = 1;
    if (arr?.measures?.length) {
      for (const m of arr.measures) {
        if (timeSec >= m.start_time && timeSec <= m.end_time) {
          mIdx = m.index + 1;
          break;
        }
        if (timeSec > m.end_time) mIdx = m.index + 1;
      }
      const totalM = arr.measures.length;
      $("time-readout").textContent = `${String(mIdx).padStart(2, "0")} / ${String(totalM).padStart(2, "0")} 小节 · ${formatTime(timeSec)}`;
    }
    scoreRenderer.updatePlayhead(timeSec, playback.isPlaying);
  },
  (playing) => {
    $("btn-play").textContent = playing ? "❚❚ 暂停" : "▶ 播放";
  }
);

// ---------------------------------------------------------------------------
// Initialization & Bootstrap
// ---------------------------------------------------------------------------

async function init() {
  try {
    const [instRes, demoRes, healthRes] = await Promise.all([
      fetch("/api/instruments"),
      fetch("/api/demos"),
      fetch("/api/health"),
    ]);
    state.instruments = await instRes.json();
    state.demos = await demoRes.json();
    const health = await healthRes.json();

    if (!health.engines?.ai_basic_pitch) {
      const aiRadio = document.querySelector('input[name="engine"][value="ai"]');
      const dspRadio = document.querySelector('input[name="engine"][value="dsp"]');
      if (aiRadio) aiRadio.disabled = true;
      if (dspRadio) dspRadio.checked = true;
      state.setupConfig.engine = "dsp";
    }

    state.demucsAvailable = Boolean(health.engines?.stem_separator_demucs);
    state.demucsDevice = health.torch_device || "cpu";
    syncDemucsBadgeAndControls();
  } catch (err) {
    showToast("初始化数据失败，请确认后端服务正在运行");
  }

  renderDemoList();
  bindSetupEvents();
  bindWorkstationEvents();
  window.addEventListener("resize", () => {
    if (state.job?.arrangement) {
      scoreRenderer.render(state.job.arrangement);
    }
    if (!$("trim-panel").classList.contains("hidden")) {
      renderSetupWaveform();
    }
  });
}

function syncDemucsBadgeAndControls() {
  const badge = $("demucs-status-badge");
  const chk = $("chk-demucs");
  const card = chk?.closest(".demucs-toggle-card");
  if (!badge || !chk) return;

  if (state.demucsAvailable) {
    const devLabel =
      state.demucsDevice === "remote-gpu"
        ? "云端 GPU 加速"
        : state.demucsDevice === "cuda"
          ? "CUDA GPU 加速"
          : state.demucsDevice === "mps"
            ? "Apple MPS 加速"
            : "CPU 就绪";
    badge.textContent = `htdemucs_6s · ${devLabel}`;
    badge.classList.add("ready");
    chk.disabled = false;
  } else {
    badge.textContent = "未安装 Demucs";
    badge.classList.remove("ready");
    chk.checked = false;
    chk.disabled = true;
    state.setupConfig.separateStems = false;
  }

  chk.checked = state.setupConfig.separateStems;
  if (card) card.classList.toggle("active", state.setupConfig.separateStems);
  $("setup-stem-wrap")?.classList.toggle("hidden", !state.setupConfig.separateStems);
  document.querySelectorAll("#setup-stem-group .stem-chip-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.stem === state.setupConfig.targetStem);
  });
}

function setSetupSeparateStems(enabled, targetStem = null) {
  if (!state.demucsAvailable) {
    state.setupConfig.separateStems = false;
  } else {
    state.setupConfig.separateStems = Boolean(enabled);
  }
  if (targetStem) {
    state.setupConfig.targetStem = targetStem;
  }
  syncDemucsBadgeAndControls();
}

function renderDemoList() {
  const container = $("demo-list");
  container.innerHTML = "";
  for (const demo of state.demos) {
    const card = document.createElement("div");
    card.className = `demo-card ${state.selectedDemoId === demo.id ? "active" : ""}`;
    card.dataset.demoId = demo.id;
    card.innerHTML = `
      <div class="demo-info">
        <div class="demo-title">${demo.title}</div>
        <div class="demo-sub">${demo.subtitle} · ${demo.duration.toFixed(1)}s</div>
        <div class="demo-tags">
          ${demo.tags.map((t) => `<span class="demo-tag">${t}</span>`).join("")}
        </div>
      </div>
      <button type="button" class="btn btn-sm btn-secondary demo-preview-btn" data-preview="${demo.id}">
        ${state.previewPlayingId === demo.id ? "■ 停止" : "▶ 试听"}
      </button>
    `;

    card.addEventListener("click", (e) => {
      if (e.target.closest("[data-preview]")) return;
      selectDemoTrack(demo);
    });
    card.querySelector("[data-preview]").addEventListener("click", (e) => {
      e.stopPropagation();
      toggleDemoPreview(demo);
    });
    container.appendChild(card);
  }
}

// ---------------------------------------------------------------------------
// Source Selection, Preview & Waveform Trim
// ---------------------------------------------------------------------------

function stopSourcePreview() {
  state.previewAudio.pause();
  state.previewPlayingId = null;
  clearInterval(state.previewTimer);
  $("btn-preview-source").textContent = "▶ 试听原曲";
  document.querySelectorAll(".demo-preview-btn").forEach((b) => (b.textContent = "▶ 试听"));
}

function toggleDemoPreview(demo) {
  if (state.previewPlayingId === demo.id) {
    stopSourcePreview();
    return;
  }
  stopSourcePreview();
  state.previewAudio.src = demo.audio_url;
  state.previewAudio.currentTime = 0;
  state.previewAudio.play().catch(() => {});
  state.previewPlayingId = demo.id;
  const btn = document.querySelector(`[data-preview="${demo.id}"]`);
  if (btn) btn.textContent = "■ 停止";
  state.previewAudio.onended = () => stopSourcePreview();
}

async function decodePreviewSource(urlOrBlob, fallbackDuration = 15) {
  $("trim-panel").classList.remove("hidden");
  state.sourceDuration = fallbackDuration;
  state.sourcePeaks = new Array(100).fill(0.35);
  syncTrimSliders(fallbackDuration);
  renderSetupWaveform();

  try {
    const arrBuf =
      urlOrBlob instanceof Blob
        ? await urlOrBlob.arrayBuffer()
        : await (await fetch(urlOrBlob)).arrayBuffer();
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    const decoded = await ctx.decodeAudioData(arrBuf);
    state.sourceDuration = decoded.duration;
    state.sourcePeaks = extractPeaksFromAudioBuffer(decoded, 120);
    syncTrimSliders(decoded.duration);
    renderSetupWaveform();
    ctx.close().catch(() => {});
  } catch (_) {
    if (state.previewAudio.src) {
      state.previewAudio.onloadedmetadata = () => {
        if (Number.isFinite(state.previewAudio.duration) && state.previewAudio.duration > 0) {
          state.sourceDuration = state.previewAudio.duration;
          syncTrimSliders(state.previewAudio.duration);
          renderSetupWaveform();
        }
      };
    }
  }
}

function syncTrimSliders(duration) {
  const dur = Math.max(1, Math.round(duration * 2) / 2);
  state.trimStart = 0;
  state.trimEnd = Math.min(dur, 300);
  const sIn = $("trim-start-input");
  const eIn = $("trim-end-input");
  sIn.max = String(dur);
  sIn.value = "0";
  eIn.max = String(dur);
  eIn.value = String(state.trimEnd);
  $("trim-time-readout").textContent = `${formatMMSS(0)} — ${formatMMSS(state.trimEnd)}`;
}

function renderSetupWaveform(playSec = -1) {
  drawWaveform(
    $("setup-waveform-canvas"),
    state.sourcePeaks,
    state.sourceDuration,
    state.trimStart,
    state.trimEnd,
    playSec
  );
}

function selectFile(file) {
  stopSourcePreview();
  state.selectedFile = file;
  state.selectedDemoId = null;
  document.querySelectorAll(".demo-card").forEach((c) => c.classList.remove("active"));
  $("selected-source-label").textContent = `已选择文件: ${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
  $("selected-file-banner").classList.remove("hidden");
  $("btn-transcribe").disabled = false;
  $("setup-status-note").textContent = "若上传完整多乐器歌曲，建议开启上方第 4 步「AI 6轨音源分离」";

  const objUrl = URL.createObjectURL(file);
  state.previewAudio.src = objUrl;
  decodePreviewSource(file, 30);
}

function selectDemoTrack(demo) {
  stopSourcePreview();
  state.selectedFile = null;
  state.selectedDemoId = demo.id;
  $("audio-file-input").value = "";
  document.querySelectorAll(".demo-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.demoId === demo.id);
  });
  $("selected-source-label").textContent = `已选择示例: ${demo.title}`;
  $("selected-file-banner").classList.remove("hidden");
  $("btn-transcribe").disabled = false;

  setSetupInstrument(demo.recommended_instrument);
  if (demo.id === "pop_band_mix" && state.demucsAvailable) {
    state.userPickedStem = false;
    setSetupSeparateStems(true, "guitar");
    $("setup-status-note").textContent = "已为完整乐队混音自动开启 Meta Demucs 6轨分轨（优先提取吉他轨）";
  } else {
    $("setup-status-note").textContent = `推荐乐器「${demo.recommended_instrument === "ukulele" ? "尤克里里" : "吉他"}」，可随时切换`;
  }

  state.previewAudio.src = demo.audio_url;
  decodePreviewSource(demo.audio_url, demo.duration);
}

function clearSelectedSource() {
  stopSourcePreview();
  state.selectedFile = null;
  state.selectedDemoId = null;
  $("audio-file-input").value = "";
  $("selected-file-banner").classList.add("hidden");
  $("trim-panel").classList.add("hidden");
  $("btn-transcribe").disabled = true;
  $("setup-status-note").textContent = "请先上传音频文件，或点击左侧任意示例曲目";
  document.querySelectorAll(".demo-card").forEach((c) => c.classList.remove("active"));
}

function setSetupInstrument(instId) {
  state.setupConfig.instrument = instId;
  document.querySelectorAll("#setup-instrument-grid .inst-card").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.instrument === instId);
  });
  if (!state.userPickedStem) {
    state.setupConfig.targetStem = recommendedStemForInstrument(instId);
    syncDemucsBadgeAndControls();
  }
}

function bindSetupEvents() {
  const dropzone = $("dropzone");
  const fileInput = $("audio-file-input");

  dropzone.addEventListener("click", (e) => {
    if (e.target.closest("#btn-clear-source")) return;
    fileInput.click();
  });
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (file) selectFile(file);
  });
  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) selectFile(file);
  });

  $("btn-clear-source").addEventListener("click", (e) => {
    e.stopPropagation();
    clearSelectedSource();
  });

  $("trim-start-input").addEventListener("input", (e) => {
    const v = parseFloat(e.target.value);
    state.trimStart = Math.min(v, state.trimEnd - 0.5);
    e.target.value = String(state.trimStart);
    $("trim-time-readout").textContent = `${formatMMSS(state.trimStart)} — ${formatMMSS(state.trimEnd)}`;
    renderSetupWaveform();
  });

  $("trim-end-input").addEventListener("input", (e) => {
    const v = parseFloat(e.target.value);
    state.trimEnd = Math.max(v, state.trimStart + 0.5);
    e.target.value = String(state.trimEnd);
    $("trim-time-readout").textContent = `${formatMMSS(state.trimStart)} — ${formatMMSS(state.trimEnd)}`;
    renderSetupWaveform();
  });

  $("btn-preview-source").addEventListener("click", () => {
    if (state.previewPlayingId === "setup") {
      stopSourcePreview();
      renderSetupWaveform();
      return;
    }
    stopSourcePreview();
    state.previewAudio.currentTime = state.trimStart;
    state.previewAudio.play().catch(() => {});
    state.previewPlayingId = "setup";
    $("btn-preview-source").textContent = "■ 停止试听";
    state.previewTimer = setInterval(() => {
      const cur = state.previewAudio.currentTime;
      renderSetupWaveform(cur);
      if (cur >= state.trimEnd || state.previewAudio.ended) {
        stopSourcePreview();
        renderSetupWaveform();
      }
    }, 60);
  });

  $("setup-waveform-canvas").addEventListener("click", (e) => {
    if (!state.sourceDuration) return;
    const rect = e.target.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const sec = frac * state.sourceDuration;
    state.previewAudio.currentTime = sec;
    renderSetupWaveform(sec);
  });

  // Setup instrument, mode, engine
  document.querySelectorAll("#setup-instrument-grid .inst-card").forEach((btn) => {
    btn.addEventListener("click", () => setSetupInstrument(btn.dataset.instrument));
  });

  document.querySelectorAll("#setup-mode-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.setupConfig.mode = btn.dataset.mode;
      document.querySelectorAll("#setup-mode-group .seg-btn").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
    });
  });

  document.querySelectorAll("#setup-engine-group .engine-option").forEach((lbl) => {
    lbl.addEventListener("click", () => {
      const inp = lbl.querySelector("input");
      if (inp.disabled) return;
      inp.checked = true;
      state.setupConfig.engine = inp.value;
      document.querySelectorAll("#setup-engine-group .engine-option").forEach((o) =>
        o.classList.toggle("active", o === lbl)
      );
    });
  });

  $("chk-demucs").addEventListener("change", (e) => {
    setSetupSeparateStems(e.target.checked);
  });

  document.querySelectorAll("#setup-stem-group .stem-chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.userPickedStem = true;
      state.setupConfig.targetStem = btn.dataset.stem;
      syncDemucsBadgeAndControls();
    });
  });

  $("btn-transcribe").addEventListener("click", runTranscription);
}

// ---------------------------------------------------------------------------
// Transcription Execution
// ---------------------------------------------------------------------------

async function runTranscription() {
  stopSourcePreview();
  const btn = $("btn-transcribe");
  const prog = $("progress-panel");
  const stageLbl = $("progress-stage-label");
  const pctLbl = $("progress-percent");
  const fill = $("progress-fill");

  btn.disabled = true;
  prog.classList.remove("hidden");

  const useDemucs = state.setupConfig.separateStems && state.demucsAvailable;
  const stages = useDemucs
    ? [
        [15, "正在解码立体声音频 (44.1 kHz)..."],
        [40, "正在运行 Meta Demucs htdemucs_6s 6轨 AI 音源分离..."],
        [68, "正在提取无鼓伴奏节拍、和弦并识别目标音轨音高..."],
        [90, "正在执行指板人体工学编排与把位优化..."],
      ]
    : [
        [18, "正在解码并重采样音频..."],
        [45, state.setupConfig.engine === "dsp" ? "正在执行 DSP CQT / pYIN 频谱分析..." : "正在运行 Basic Pitch AI 神经网络音高识别..."],
        [72, "正在提取节拍网格、调式与和弦进行..."],
        [90, "正在执行指板人体工学编排与把位优化..."],
      ];

  let stageIdx = 0;
  const applyStage = (idx) => {
    const [pct, text] = stages[Math.min(idx, stages.length - 1)];
    fill.style.width = `${pct}%`;
    pctLbl.textContent = `${pct}%`;
    stageLbl.textContent = text;
  };
  applyStage(0);
  const timer = setInterval(() => {
    stageIdx = Math.min(stageIdx + 1, stages.length - 1);
    applyStage(stageIdx);
  }, useDemucs ? 2400 : 1100);

  try {
    const fd = new FormData();
    if (state.selectedFile) {
      fd.append("file", state.selectedFile);
    } else if (state.selectedDemoId) {
      fd.append("demo_id", state.selectedDemoId);
    }
    const instSpec = state.instruments.find((i) => i.id === state.setupConfig.instrument);
    fd.append("engine", state.setupConfig.engine);
    fd.append("instrument", state.setupConfig.instrument);
    fd.append("tuning", instSpec ? instSpec.default_tuning : "standard");
    fd.append("mode", state.setupConfig.mode);
    fd.append("trim_start", String(state.trimStart));
    if (state.trimEnd > 0) fd.append("trim_end", String(state.trimEnd));
    fd.append("separate_stems", useDemucs ? "true" : "false");
    fd.append("target_stem", state.setupConfig.targetStem || "guitar");

    const res = await fetch("/api/transcribe", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "扒谱失败，请重试");
    }

    clearInterval(timer);
    fill.style.width = "100%";
    pctLbl.textContent = "100%";
    stageLbl.textContent = "扒谱完成！";

    openWorkstation(data);
  } catch (err) {
    clearInterval(timer);
    prog.classList.add("hidden");
    btn.disabled = false;
    showToast(err.message || "扒谱解析出错");
  }
}

// ---------------------------------------------------------------------------
// Stage 2: Workstation
// ---------------------------------------------------------------------------

function openWorkstation(jobData) {
  state.job = jobData;
  state.monitorMode = jobData.stem_separation_used ? "stem" : "full";
  const arr = jobData.arrangement;
  state.arrangeParams = {
    instrument: arr.instrument,
    tuning: arr.tuning,
    mode: arr.mode,
    capo: arr.capo,
    transpose: arr.transpose,
    quantize: arr.quantize,
    sensitivity: 0.5,
    max_polyphony: state.instruments.find((i) => i.id === arr.instrument)?.default_polyphony || 4,
  };

  $("setup-section").classList.add("hidden");
  $("workstation-section").classList.remove("hidden");
  $("btn-new-track").classList.remove("hidden");
  $("export-dropdown-wrap").classList.remove("hidden");
  $("header-track-summary").classList.remove("hidden");

  $("header-track-title").textContent = jobData.title;
  $("header-track-meta").textContent = `${jobData.bpm} BPM · ${jobData.key}`;

  playback.load(getActiveMonitorUrl(jobData), arr, jobData.duration);
  playback.setOriginalVolume(parseFloat($("vol-original").value));
  playback.setSynthVolume(parseFloat($("vol-synth").value));

  renderStemBar();
  syncWorkstationControls();
  renderScoreSheet();
}

function renderStemBar() {
  const bar = $("stem-bar");
  const job = state.job;
  if (!bar || !job) return;

  bar.classList.toggle("loading", state.switchingStem);

  if (job.stem_separation_used) {
    bar.classList.remove("hidden");
    const stems = job.available_stems || [];
    const transcribableStems = stems.filter((s) => s.transcribable);
    const drumsStem = stems.find((s) => s.id === "drums");

    const pillsHtml = [
      ...transcribableStems.map((s) => {
        const active = job.active_stem === s.id ? "active" : "";
        const pct = Math.round((s.energy_ratio || 0) * 100);
        return `<button type="button" class="stem-pill ${active}" data-switch-stem="${s.id}" title="${s.description}">
          <span>${s.short_label}</span><span class="stem-pill-pct">${pct}%</span>
        </button>`;
      }),
      `<button type="button" class="stem-pill ${job.active_stem === "full" ? "active" : ""}" data-switch-stem="full" title="使用未分离的原曲混音扒谱">
        <span>原曲混音</span>
      </button>`,
      drumsStem
        ? `<span class="stem-pill drums-info" title="${drumsStem.description}">
            鼓组 ${Math.round((drumsStem.energy_ratio || 0) * 100)}% · 已滤除
          </span>`
        : "",
    ].join("");

    const monStemActive = state.monitorMode === "stem" ? "active" : "";
    const monFullActive = state.monitorMode === "full" ? "active" : "";
    const activeLabel = STEM_LABELS[job.active_stem] || job.active_stem;

    bar.innerHTML = `
      <div class="stem-bar-row">
        <div class="stem-bar-left">
          <span class="stem-bar-label">AI 6轨音轨 (${activeLabel})</span>
          <div class="stem-bar-pills">${pillsHtml}</div>
        </div>
        <div class="stem-monitor-group">
          <span class="stem-bar-label">原曲监听:</span>
          <div class="segmented-control segmented-sm">
            <button type="button" class="seg-btn ${monStemActive}" data-monitor="stem" ${job.active_stem === "full" ? "disabled" : ""}>当前分轨</button>
            <button type="button" class="seg-btn ${monFullActive}" data-monitor="full">完整混音</button>
          </div>
        </div>
      </div>
    `;

    bar.querySelectorAll("[data-switch-stem]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextStem = btn.dataset.switchStem;
        if (nextStem && nextStem !== state.job.active_stem && !state.switchingStem) {
          switchJobStem(nextStem);
        }
      });
    });

    bar.querySelectorAll("[data-monitor]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        const mode = btn.dataset.monitor;
        if (mode === state.monitorMode) return;
        state.monitorMode = mode;
        playback.setAudioUrl(getActiveMonitorUrl(state.job));
        renderStemBar();
        showToast(mode === "stem" ? `原曲监听已切为「${STEM_LABELS[state.job.active_stem] || "当前分轨"}」` : "原曲监听已切为「完整混音」");
      });
    });
    return;
  }

  if (state.demucsAvailable) {
    bar.classList.remove("hidden");
    const recStem = recommendedStemForInstrument(state.arrangeParams.instrument);
    const recLabel = STEM_LABELS[recStem] || recStem;
    bar.innerHTML = `
      <div class="stem-upsell-row">
        <span class="stem-upsell-text">当前按整曲混音扒谱。如果包含人声或鼓组干扰，可随时开启 Meta Demucs 6轨 AI 分离（推荐先提取「${recLabel}」）。</span>
        <button id="btn-lazy-demucs" type="button" class="btn btn-sm btn-secondary">
          开启 Demucs 6轨 AI 分轨
        </button>
      </div>
    `;
    $("btn-lazy-demucs").addEventListener("click", () => {
      if (!state.switchingStem) switchJobStem(recStem);
    });
    return;
  }

  bar.classList.add("hidden");
}

async function switchJobStem(stemId) {
  if (!state.job || state.switchingStem) return;
  closeNotePopover();
  state.switchingStem = true;
  renderStemBar();
  showToast(
    state.job.stem_separation_used
      ? `正在切换至「${STEM_LABELS[stemId] || stemId}」并重新识谱...`
      : `正在运行 Demucs 6轨 AI 分离并提取「${STEM_LABELS[stemId] || stemId}」...`
  );

  try {
    const res = await fetch(`/api/jobs/${state.job.job_id}/stem`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        stem: stemId,
        ...state.arrangeParams,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "音轨切换失败");

    state.job = data;
    state.monitorMode = data.active_stem === "full" ? "full" : "stem";
    playback.updateArrangement(data.arrangement, data.duration);
    playback.setAudioUrl(getActiveMonitorUrl(data));

    $("header-track-meta").textContent = `${data.bpm} BPM · ${data.key}`;
    syncWorkstationControls();
    renderScoreSheet();
    showToast(`已切换为「${STEM_LABELS[data.active_stem] || data.active_stem}」，识别出 ${data.note_count} 个音符`);
  } catch (err) {
    showToast(err.message || "切换分轨失败");
  } finally {
    state.switchingStem = false;
    renderStemBar();
  }
}

function syncWorkstationControls() {
  const p = state.arrangeParams;
  const instSpec = state.instruments.find((i) => i.id === p.instrument);

  document.querySelectorAll("#ws-instrument-tabs .tab-pill").forEach((b) =>
    b.classList.toggle("active", b.dataset.instrument === p.instrument)
  );

  const tuningSel = $("ws-tuning-select");
  tuningSel.innerHTML = "";
  if (instSpec) {
    for (const t of instSpec.tunings) {
      const opt = document.createElement("option");
      opt.value = t.id;
      opt.textContent = t.name;
      if (t.id === p.tuning) opt.selected = true;
      tuningSel.appendChild(opt);
    }
  }

  document.querySelectorAll("#ws-mode-group .seg-btn").forEach((b) =>
    b.classList.toggle("active", b.dataset.mode === p.mode)
  );

  const capoWrap = $("ws-capo-wrap");
  if (instSpec && instSpec.supports_capo) {
    capoWrap.classList.remove("hidden");
    $("ws-capo-select").value = String(p.capo);
    const rec = state.job?.arrangement?.recommended_capo ?? 0;
    const recBtn = $("btn-apply-capo");
    if (rec > 0 && rec !== p.capo) {
      recBtn.textContent = `推荐 Capo ${rec} · 应用`;
      recBtn.classList.remove("hidden");
    } else {
      recBtn.classList.add("hidden");
    }
  } else {
    capoWrap.classList.add("hidden");
  }

  $("transpose-value").textContent = p.transpose > 0 ? `+${p.transpose}` : String(p.transpose);
  $("adv-quantize-select").value = p.quantize;
  $("adv-sens-input").value = String(p.sensitivity);
  $("adv-sens-val").textContent = p.sensitivity.toFixed(2);
  $("adv-poly-input").value = String(p.max_polyphony);
  $("adv-poly-val").textContent = String(p.max_polyphony);
}

function renderScoreSheet() {
  const job = state.job;
  const arr = job.arrangement;

  $("sheet-title").textContent = job.title;
  const stemSuffix = job.stem_separation_used ? ` · ${STEM_LABELS[job.active_stem] || job.active_stem}` : "";
  $("sheet-subtitle").textContent = `${arr.instrument_name} · ${arr.tuning_name} · ${
    arr.mode === "fingerstyle" ? "指弹独奏编配" : arr.mode === "chords" ? "弹唱伴奏编配" : "主旋律单音"
  }${stemSuffix}`;

  const engineLabel =
    job.engine === "ai" ? "AI Basic Pitch" : job.engine === "hybrid" ? "AI + DSP 混合" : "DSP Librosa";
  const stars = "★".repeat(arr.difficulty.level) + "☆".repeat(5 - arr.difficulty.level);
  const badges = [
    ["调式", arr.key],
    ["速度", `${arr.bpm} BPM`],
    ["拍号", "4/4"],
    ...(job.stem_separation_used ? [["音轨", STEM_LABELS[job.active_stem] || job.active_stem]] : []),
    ...(arr.capo > 0 ? [["变调夹", `Capo ${arr.capo}`]] : []),
    ["难度", `${stars} ${arr.difficulty.label}`],
    ["引擎", engineLabel],
  ];
  $("sheet-badges").innerHTML = badges
    .map(([k, v]) => `<div class="meta-badge"><span>${k}</span><strong>${v}</strong></div>`)
    .join("");

  const hintEl = $("capo-hint-banner");
  const instSpec = state.instruments.find((i) => i.id === arr.instrument);
  if (instSpec?.supports_capo && arr.capo_reason) {
    hintEl.textContent = `💡 智能把位建议：${arr.capo_reason}`;
    hintEl.classList.remove("hidden");
  } else {
    hintEl.classList.add("hidden");
  }

  const chordSec = $("chord-diagrams-section");
  const chordStrip = $("chord-strip");
  chordStrip.innerHTML = "";
  if (arr.unique_chords && arr.unique_chords.length > 0) {
    chordSec.classList.remove("hidden");
    for (const diag of arr.unique_chords) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chord-box-btn";
      btn.title = `点击试听 ${diag.name} 和弦扫弦`;
      btn.appendChild(createChordDiagramSVG(diag));
      if (diag.sounding_name && diag.sounding_name !== diag.name) {
        const sub = document.createElement("div");
        sub.className = "chord-box-sounding";
        sub.textContent = `实音 ${diag.sounding_name}`;
        btn.appendChild(sub);
      }
      btn.addEventListener("click", () => {
        playback.synth.strumChord(diag.frets, arr.string_open_midis, arr.capo, arr.instrument);
      });
      chordStrip.appendChild(btn);
    }
  } else {
    chordSec.classList.add("hidden");
  }

  scoreRenderer.render(arr);
  $("ascii-pre").textContent = arr.ascii_tab || "";

  const totalM = arr.measures?.length || 1;
  $("time-readout").textContent = `01 / ${String(totalM).padStart(2, "0")} 小节 · ${formatTime(playback.getCurrentTime())}`;
}

async function requestRearrange() {
  if (!state.job) return;
  closeNotePopover();
  try {
    const res = await fetch(`/api/jobs/${state.job.job_id}/arrange`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.arrangeParams),
    });
    const arr = await res.json();
    if (!res.ok) throw new Error(arr.detail || "重新排谱失败");
    state.job.arrangement = arr;
    playback.updateArrangement(arr, state.job.duration);
    syncWorkstationControls();
    renderStemBar();
    renderScoreSheet();
  } catch (err) {
    showToast(err.message || "排谱更新失败");
  }
}

// ---------------------------------------------------------------------------
// Note Fingering Popover
// ---------------------------------------------------------------------------

function openNotePopover(note, event) {
  playback.synth.triggerNote(note.midi, Math.max(0.45, note.duration_sec), state.arrangeParams.instrument);
  state.activePopoverNote = note;
  const pop = $("note-popover");
  $("pop-note-name").textContent = `${note.note_name} (简谱 ${note.jianpu})`;

  const arr = state.job.arrangement;
  if (note.string >= 0 && note.fret >= 0) {
    const sLabel = arr.string_names[note.string] || `${note.string + 1}弦`;
    $("pop-note-meta").textContent = `${note.string + 1}弦 (${sLabel}) · 第 ${note.fret} 品`;
  } else if (note.kalimba_tine) {
    $("pop-note-meta").textContent = `卡林巴 ${note.kalimba_tine.hand === "L" ? "左拇指" : "右拇指"}`;
  } else {
    $("pop-note-meta").textContent = `MIDI ${note.midi}`;
  }

  const altsSec = $("pop-alts-section");
  const altsList = $("pop-alts-list");
  altsList.innerHTML = "";

  if (note.alternatives && note.alternatives.length > 0 && note.string >= 0) {
    altsSec.classList.remove("hidden");
    for (const alt of note.alternatives) {
      const sName = arr.string_names[alt.string] || "";
      const isCur = alt.string === note.string && alt.fret === note.fret;
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `alt-chip ${isCur ? "active" : ""}`;
      chip.textContent = `${alt.string + 1}弦(${sName}) ${alt.fret}品`;
      chip.addEventListener("click", () => patchSelectedNote(note.id, alt.string, alt.fret, false));
      altsList.appendChild(chip);
    }
  } else {
    altsSec.classList.add("hidden");
  }

  pop.classList.remove("hidden");
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const x = Math.min(vw - 275, Math.max(12, event.clientX + 12));
  const y = Math.min(vh - 200, Math.max(60, event.clientY + 12));
  pop.style.left = `${x}px`;
  pop.style.top = `${y}px`;
}

function closeNotePopover() {
  $("note-popover").classList.add("hidden");
  state.activePopoverNote = null;
  scoreRenderer.selectedNoteId = null;
  scoreRenderer._refreshSelectedClasses();
}

async function patchSelectedNote(noteId, stringIdx, fret, del) {
  if (!state.job) return;
  try {
    const res = await fetch(`/api/jobs/${state.job.job_id}/note`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        note_id: noteId,
        string: stringIdx,
        fret: fret,
        delete: del,
      }),
    });
    const arr = await res.json();
    if (!res.ok) throw new Error(arr.detail || "修改音符失败");
    state.job.arrangement = arr;
    playback.updateArrangement(arr, state.job.duration);
    closeNotePopover();
    renderScoreSheet();
    showToast(del ? "已移除该音符" : "已切换把位并同步到导出乐谱");
  } catch (err) {
    showToast(err.message || "更新音符失败");
  }
}

// ---------------------------------------------------------------------------
// Workstation Controls & Export
// ---------------------------------------------------------------------------

function bindWorkstationEvents() {
  $("btn-new-track").addEventListener("click", () => {
    playback.stop();
    closeNotePopover();
    $("workstation-section").classList.add("hidden");
    $("setup-section").classList.remove("hidden");
    $("btn-new-track").classList.add("hidden");
    $("export-dropdown-wrap").classList.add("hidden");
    $("header-track-summary").classList.add("hidden");
    $("progress-panel").classList.add("hidden");
    $("btn-transcribe").disabled = !(state.selectedFile || state.selectedDemoId);
  });

  $("btn-play").addEventListener("click", () => {
    if (playback.isPlaying) playback.pause();
    else playback.play();
  });
  $("btn-stop").addEventListener("click", () => playback.stop());

  $("vol-original").addEventListener("input", (e) => playback.setOriginalVolume(parseFloat(e.target.value)));
  $("vol-synth").addEventListener("input", (e) => playback.setSynthVolume(parseFloat(e.target.value)));

  $("btn-mute-original").addEventListener("click", (e) => {
    const active = e.target.classList.toggle("active");
    playback.setOriginalMuted(!active);
  });
  $("btn-mute-synth").addEventListener("click", (e) => {
    const active = e.target.classList.toggle("active");
    playback.setSynthMuted(!active);
  });

  $("speed-select").addEventListener("change", (e) => playback.setSpeed(parseFloat(e.target.value)));
  $("btn-loop").addEventListener("click", (e) => {
    const next = !playback.loop;
    playback.setLoop(next);
    e.target.textContent = `循环: ${next ? "开" : "关"}`;
    e.target.setAttribute("aria-pressed", String(next));
  });

  document.querySelectorAll("#ws-instrument-tabs .tab-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const nextInst = btn.dataset.instrument;
      if (nextInst === state.arrangeParams.instrument) return;
      const spec = state.instruments.find((i) => i.id === nextInst);
      state.arrangeParams.instrument = nextInst;
      state.arrangeParams.tuning = spec ? spec.default_tuning : "standard";
      state.arrangeParams.capo = 0;
      state.arrangeParams.max_polyphony = spec ? spec.default_polyphony : 4;
      if ((nextInst === "bass" || nextInst === "kalimba" || nextInst === "jianpu") && state.arrangeParams.mode === "chords") {
        state.arrangeParams.mode = "fingerstyle";
      }
      requestRearrange();
    });
  });

  $("ws-tuning-select").addEventListener("change", (e) => {
    state.arrangeParams.tuning = e.target.value;
    requestRearrange();
  });

  document.querySelectorAll("#ws-mode-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.arrangeParams.mode = btn.dataset.mode;
      requestRearrange();
    });
  });

  $("ws-capo-select").addEventListener("change", (e) => {
    state.arrangeParams.capo = parseInt(e.target.value, 10) || 0;
    requestRearrange();
  });

  $("btn-apply-capo").addEventListener("click", () => {
    const rec = state.job?.arrangement?.recommended_capo ?? 0;
    state.arrangeParams.capo = rec;
    requestRearrange();
  });

  $("btn-transpose-down").addEventListener("click", () => {
    state.arrangeParams.transpose = Math.max(-12, state.arrangeParams.transpose - 1);
    requestRearrange();
  });
  $("btn-transpose-up").addEventListener("click", () => {
    state.arrangeParams.transpose = Math.min(12, state.arrangeParams.transpose + 1);
    requestRearrange();
  });

  $("btn-advanced-toggle").addEventListener("click", (e) => {
    e.stopPropagation();
    $("advanced-popover").classList.toggle("hidden");
  });
  $("adv-quantize-select").addEventListener("change", (e) => {
    state.arrangeParams.quantize = e.target.value;
    requestRearrange();
  });
  $("adv-sens-input").addEventListener("input", (e) => {
    $("adv-sens-val").textContent = parseFloat(e.target.value).toFixed(2);
  });
  $("adv-sens-input").addEventListener("change", (e) => {
    state.arrangeParams.sensitivity = parseFloat(e.target.value);
    requestRearrange();
  });
  $("adv-poly-input").addEventListener("input", (e) => {
    $("adv-poly-val").textContent = e.target.value;
  });
  $("adv-poly-input").addEventListener("change", (e) => {
    state.arrangeParams.max_polyphony = parseInt(e.target.value, 10) || 4;
    requestRearrange();
  });

  document.querySelectorAll("#score-view-tabs .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const view = btn.dataset.view;
      state.activeView = view;
      document.querySelectorAll("#score-view-tabs .seg-btn").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      $("svg-score-container").classList.toggle("hidden", view !== "svg");
      $("chordsheet-container").classList.toggle("hidden", view !== "chordsheet");
      $("ascii-container").classList.toggle("hidden", view !== "ascii");
    });
  });

  $("btn-copy-ascii").addEventListener("click", async () => {
    const text = state.job?.arrangement?.ascii_tab || "";
    try {
      await navigator.clipboard.writeText(text);
      showToast("已复制文本谱到剪贴板");
    } catch (_) {
      showToast("复制失败，请手动选中复制");
    }
  });

  $("pop-close-btn").addEventListener("click", closeNotePopover);
  $("pop-audition-btn").addEventListener("click", () => {
    if (state.activePopoverNote) {
      playback.synth.triggerNote(state.activePopoverNote.midi, 0.85, state.arrangeParams.instrument);
    }
  });
  $("pop-delete-btn").addEventListener("click", () => {
    if (state.activePopoverNote) {
      patchSelectedNote(state.activePopoverNote.id, null, null, true);
    }
  });

  $("btn-export-toggle").addEventListener("click", (e) => {
    e.stopPropagation();
    const menu = $("export-menu");
    const open = menu.classList.toggle("hidden");
    $("btn-export-toggle").setAttribute("aria-expanded", String(!open));
  });
  document.querySelectorAll("[data-export]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!state.job) return;
      const fmt = btn.dataset.export;
      $("export-menu").classList.add("hidden");
      window.location.href = `/api/jobs/${state.job.job_id}/export/${fmt}`;
    });
  });
  $("btn-print-score").addEventListener("click", () => {
    $("export-menu").classList.add("hidden");
    window.print();
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest("#export-dropdown-wrap")) {
      $("export-menu").classList.add("hidden");
    }
    if (!e.target.closest(".advanced-wrap")) {
      $("advanced-popover").classList.add("hidden");
    }
    if (!e.target.closest("#note-popover") && !e.target.closest(".tab-note-group")) {
      closeNotePopover();
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeNotePopover();
      $("advanced-popover").classList.add("hidden");
      $("export-menu").classList.add("hidden");
    }
    if (e.code === "Space" && !$("workstation-section").classList.contains("hidden")) {
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || tag === "BUTTON") return;
      e.preventDefault();
      if (playback.isPlaying) playback.pause();
      else playback.play();
    }
  });
}

init();
