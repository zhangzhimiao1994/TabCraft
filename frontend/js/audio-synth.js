/**
 * Web Audio Plucked Instrument Synthesizer & Synchronized Multi-Track Player
 */

export function midiToFreq(midi) {
  return 440.0 * Math.pow(2, (midi - 69) / 12);
}

export class AcousticSynth {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.volume = 0.9;
    this.muted = false;
  }

  ensureContext() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.muted ? 0 : this.volume;
      this.masterGain.connect(this.ctx.destination);
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  setVolume(vol) {
    this.volume = Math.max(0, Math.min(1, vol));
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(this.muted ? 0 : this.volume, this.ctx.currentTime, 0.015);
    }
  }

  setMuted(muted) {
    this.muted = !!muted;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(this.muted ? 0 : this.volume, this.ctx.currentTime, 0.015);
    }
  }

  triggerNote(midi, durationSec = 0.7, instrument = "guitar", when = null, velocity = 0.75) {
    const ctx = this.ensureContext();
    const t0 = when !== null ? when : ctx.currentTime + 0.005;
    const freq = midiToFreq(midi);
    const dur = Math.max(0.18, Math.min(2.6, durationSec));
    const amp = Math.max(0.05, Math.min(0.45, velocity * 0.28));

    const env = ctx.createGain();
    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";

    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();

    if (instrument === "bass") {
      osc1.type = "sine";
      osc2.type = "triangle";
      osc1.frequency.setValueAtTime(freq, t0);
      osc2.frequency.setValueAtTime(freq, t0);
      filter.frequency.setValueAtTime(750, t0);
      filter.frequency.exponentialRampToValueAtTime(190, t0 + dur);
      env.gain.setValueAtTime(0.0001, t0);
      env.gain.linearRampToValueAtTime(amp * 1.35, t0 + 0.012);
      env.gain.exponentialRampToValueAtTime(0.0008, t0 + dur * 1.15);
    } else if (instrument === "ukulele") {
      osc1.type = "triangle";
      osc2.type = "sine";
      osc1.frequency.setValueAtTime(freq, t0);
      osc2.frequency.setValueAtTime(freq * 2.0, t0);
      filter.frequency.setValueAtTime(4200, t0);
      filter.frequency.exponentialRampToValueAtTime(950, t0 + dur * 0.7);
      env.gain.setValueAtTime(0.0001, t0);
      env.gain.linearRampToValueAtTime(amp * 0.9, t0 + 0.006);
      env.gain.exponentialRampToValueAtTime(0.0008, t0 + dur * 0.85);
    } else if (instrument === "kalimba") {
      osc1.type = "sine";
      osc2.type = "sine";
      osc1.frequency.setValueAtTime(freq, t0);
      osc2.frequency.setValueAtTime(freq * 2.75, t0); // bell tine overtone
      filter.frequency.setValueAtTime(5200, t0);
      filter.frequency.exponentialRampToValueAtTime(1400, t0 + 0.25);
      env.gain.setValueAtTime(0.0001, t0);
      env.gain.linearRampToValueAtTime(amp * 0.95, t0 + 0.004);
      env.gain.exponentialRampToValueAtTime(0.0008, t0 + Math.max(0.6, dur));
    } else if (instrument === "jianpu") {
      osc1.type = "triangle";
      osc2.type = "sine";
      osc1.frequency.setValueAtTime(freq, t0);
      osc2.frequency.setValueAtTime(freq * 2.0, t0);
      filter.frequency.setValueAtTime(3000, t0);
      filter.frequency.exponentialRampToValueAtTime(750, t0 + dur);
      env.gain.setValueAtTime(0.0001, t0);
      env.gain.linearRampToValueAtTime(amp * 0.95, t0 + 0.009);
      env.gain.exponentialRampToValueAtTime(0.0008, t0 + dur);
    } else {
      // Guitar acoustic nylon/steel pluck
      osc1.type = "sawtooth";
      osc2.type = "triangle";
      osc1.frequency.setValueAtTime(freq, t0);
      osc2.frequency.setValueAtTime(freq, t0);
      filter.frequency.setValueAtTime(Math.min(4800, freq * 7.5), t0);
      filter.frequency.exponentialRampToValueAtTime(Math.max(320, freq * 1.4), t0 + dur * 0.85);
      env.gain.setValueAtTime(0.0001, t0);
      env.gain.linearRampToValueAtTime(amp * 0.85, t0 + 0.007);
      env.gain.exponentialRampToValueAtTime(0.0008, t0 + dur * 1.1);
    }

    const osc2Gain = ctx.createGain();
    osc2Gain.gain.value = instrument === "kalimba" ? 0.14 : 0.45;
    if (instrument === "kalimba") {
      osc2Gain.gain.exponentialRampToValueAtTime(0.005, t0 + 0.18);
    }

    osc1.connect(filter);
    osc2.connect(osc2Gain);
    osc2Gain.connect(filter);
    filter.connect(env);
    env.connect(this.masterGain);

    const stopAt = t0 + dur + 0.18;
    osc1.start(t0);
    osc2.start(t0);
    osc1.stop(stopAt);
    osc2.stop(stopAt);
  }

  strumChord(fretsLowToHigh, openMidisTopToBottom, capo, instrument) {
    const ctx = this.ensureContext();
    // openMidisTopToBottom is string 0 (top) .. N-1 (bottom);
    // fretsLowToHigh is string N-1 (bottom) .. 0 (top)
    const openLowToHigh = [...openMidisTopToBottom].reverse();
    let delay = 0;
    for (let i = 0; i < fretsLowToHigh.length; i++) {
      const f = fretsLowToHigh[i];
      if (f < 0) continue;
      const baseMidi = openLowToHigh[i];
      if (typeof baseMidi !== "number") continue;
      const soundingMidi = baseMidi + f; // openMidis already include capo
      this.triggerNote(soundingMidi, 1.1, instrument, ctx.currentTime + 0.01 + delay, 0.72);
      delay += 0.026;
    }
  }
}

export class PlaybackEngine {
  constructor(onTick, onStateChange) {
    this.synth = new AcousticSynth();
    this.audioEl = new Audio();
    this.audioEl.preload = "auto";
    this.onTick = onTick;
    this.onStateChange = onStateChange;

    this.arrangement = null;
    this.notes = [];
    this.totalDuration = 0;
    this.isPlaying = false;
    this.speed = 1.0;
    this.loop = false;
    this.origVol = 0.45;
    this.origMuted = false;

    this._startPerfMs = 0;
    this._startSongSec = 0;
    this._currentSec = 0;
    this._nextNoteIdx = 0;
    this._rafId = null;
    this._schedTimer = null;
  }

  load(audioUrl, arrangement, duration) {
    this.stop();
    if (audioUrl && this.audioEl.src !== new URL(audioUrl, window.location.origin).href) {
      this.audioEl.src = audioUrl;
    }
    this.updateArrangement(arrangement, duration);
  }

  setAudioUrl(audioUrl) {
    if (!audioUrl) return;
    const targetHref = new URL(audioUrl, window.location.origin).href;
    if (this.audioEl.src === targetHref) return;
    const wasPlaying = this.isPlaying;
    const curSec = this.getCurrentTime();
    this.audioEl.pause();
    this.audioEl.src = audioUrl;
    this.audioEl.volume = this.origMuted ? 0 : this.origVol;
    this.audioEl.playbackRate = this.speed;
    const applyPosAndPlay = () => {
      try {
        if (Number.isFinite(this.audioEl.duration)) {
          this.audioEl.currentTime = Math.min(curSec, Math.max(0, this.audioEl.duration - 0.05));
        } else {
          this.audioEl.currentTime = curSec;
        }
      } catch (_) {}
      if (wasPlaying && this.isPlaying) {
        this.audioEl.play().catch(() => {});
      }
    };
    if (this.audioEl.readyState >= 1) {
      applyPosAndPlay();
    } else {
      this.audioEl.addEventListener("loadedmetadata", applyPosAndPlay, { once: true });
    }
  }

  updateArrangement(arrangement, duration) {
    this.arrangement = arrangement;
    const flat = [];
    if (arrangement?.measures) {
      for (const m of arrangement.measures) {
        for (const ev of m.events) {
          flat.push(ev);
        }
      }
    }
    flat.sort((a, b) => a.start_time - b.start_time || a.midi - b.midi);
    this.notes = flat;
    const lastMeasureEnd = arrangement?.measures?.length
      ? arrangement.measures[arrangement.measures.length - 1].end_time
      : 0;
    this.totalDuration = Math.max(duration || 0, lastMeasureEnd, 1.0);
    // Re-align scheduler cursor if currently playing
    this._syncNoteIndexTo(this._currentSec);
  }

  setOriginalVolume(vol) {
    this.origVol = Math.max(0, Math.min(1, vol));
    this.audioEl.volume = this.origMuted ? 0 : this.origVol;
  }

  setOriginalMuted(muted) {
    this.origMuted = !!muted;
    this.audioEl.volume = this.origMuted ? 0 : this.origVol;
  }

  setSynthVolume(vol) {
    this.synth.setVolume(vol);
  }

  setSynthMuted(muted) {
    this.synth.setMuted(muted);
  }

  setSpeed(speed) {
    const newSpeed = Math.max(0.25, Math.min(2.0, Number(speed) || 1.0));
    if (this.isPlaying) {
      const nowPos = this.getCurrentTime();
      this._startSongSec = nowPos;
      this._startPerfMs = performance.now();
    }
    this.speed = newSpeed;
    this.audioEl.playbackRate = newSpeed;
  }

  setLoop(loop) {
    this.loop = !!loop;
  }

  getCurrentTime() {
    if (!this.isPlaying) return this._currentSec;
    const elapsedSec = ((performance.now() - this._startPerfMs) / 1000) * this.speed;
    return this._startSongSec + elapsedSec;
  }

  _syncNoteIndexTo(sec) {
    let idx = 0;
    while (idx < this.notes.length && this.notes[idx].start_time < sec - 0.02) {
      idx++;
    }
    this._nextNoteIdx = idx;
  }

  seek(sec) {
    const clamped = Math.max(0, Math.min(this.totalDuration, sec));
    this._currentSec = clamped;
    this._startSongSec = clamped;
    this._startPerfMs = performance.now();
    this._syncNoteIndexTo(clamped);
    if (this.audioEl.src && Number.isFinite(this.audioEl.duration)) {
      this.audioEl.currentTime = Math.min(clamped, Math.max(0, this.audioEl.duration - 0.05));
    }
    this.onTick(clamped);
  }

  play() {
    if (this.isPlaying) return;
    this.synth.ensureContext();
    if (this._currentSec >= this.totalDuration - 0.05) {
      this._currentSec = 0;
    }
    this._startSongSec = this._currentSec;
    this._startPerfMs = performance.now();
    this._syncNoteIndexTo(this._currentSec);
    this.isPlaying = true;

    this.audioEl.volume = this.origMuted ? 0 : this.origVol;
    this.audioEl.playbackRate = this.speed;
    if (this.audioEl.src) {
      try {
        this.audioEl.currentTime = this._currentSec;
        this.audioEl.play().catch(() => {});
      } catch (_) {}
    }

    this._schedTimer = window.setInterval(() => this._scheduleAhead(), 40);
    const loopTick = () => {
      if (!this.isPlaying) return;
      const cur = this.getCurrentTime();
      this._currentSec = cur;
      if (cur >= this.totalDuration) {
        if (this.loop) {
          this.seek(0);
          if (this.audioEl.src) this.audioEl.play().catch(() => {});
        } else {
          this.stop();
          return;
        }
      } else {
        this.onTick(cur);
      }
      this._rafId = window.requestAnimationFrame(loopTick);
    };
    this._rafId = window.requestAnimationFrame(loopTick);
    this.onStateChange(true);
  }

  pause() {
    if (!this.isPlaying) return;
    this._currentSec = this.getCurrentTime();
    this.isPlaying = false;
    this.audioEl.pause();
    if (this._schedTimer) {
      clearInterval(this._schedTimer);
      this._schedTimer = null;
    }
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    this.onTick(this._currentSec);
    this.onStateChange(false);
  }

  stop() {
    this.isPlaying = false;
    this.audioEl.pause();
    if (this._schedTimer) {
      clearInterval(this._schedTimer);
      this._schedTimer = null;
    }
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    this._currentSec = 0;
    this._startSongSec = 0;
    this._nextNoteIdx = 0;
    try {
      if (this.audioEl.src) this.audioEl.currentTime = 0;
    } catch (_) {}
    this.onTick(0);
    this.onStateChange(false);
  }

  _scheduleAhead() {
    if (!this.isPlaying || !this.arrangement) return;
    const songNow = this.getCurrentTime();
    const lookaheadSong = 0.14 * this.speed;
    const ctx = this.synth.ensureContext();
    const ctxNow = ctx.currentTime;
    const inst = this.arrangement.instrument;

    while (this._nextNoteIdx < this.notes.length) {
      const n = this.notes[this._nextNoteIdx];
      if (n.start_time > songNow + lookaheadSong) break;
      const delaySec = Math.max(0, (n.start_time - songNow) / this.speed);
      const dur = Math.max(0.2, n.duration_sec / this.speed);
      this.synth.triggerNote(n.midi, dur, inst, ctxNow + delaySec, n.confidence || 0.8);
      this._nextNoteIdx++;
    }
  }
}
