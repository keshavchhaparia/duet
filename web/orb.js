// The call's voice orb: a core and a ring of bars that follow the live audio.
// Adapted from an earlier VoiceOrb component, redrawn
// in Duet's palette: the ring takes --accent while the agent speaks, --text while the user
// does, and a soft --dim otherwise.
//
//   idle       a slow breath
//   listening  bars follow the user's microphone
//   thinking   a short arc circles the core
//   speaking   bars follow the agent's voice, the core glows
//
// The colours come from the page's CSS variables, so light and dark mode both work.
// With prefers-reduced-motion the orb holds still and only its colour shows the state.

const BARS = 72;
const FFT_SIZE = 256;

export class VoiceOrb {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.state = "off";
    this.audio = null;                   // AudioContext, created on the first user gesture
    this.sources = { user: null, agent: null };
    this.levels = new Float32Array(BARS); // smoothed bar heights, 0..1
    this.still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.frame = this.frame.bind(this);
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
    requestAnimationFrame(this.frame);
  }

  /** Call from a click handler: browsers only start audio after a user gesture. */
  unlock() {
    this.audio ??= new AudioContext();
    return this.audio.resume();
  }

  setState(state) {
    this.state = state;
    this.canvas.dataset.state = state;
    this.canvas.setAttribute("aria-label", LABELS[state] ?? "");
  }

  /** Follow a MediaStreamTrack: who is "user" (the microphone) or "agent" (the reply audio). */
  follow(who, track) {
    if (!this.audio || !track) return;
    this.sources[who]?.source.disconnect();
    const source = this.audio.createMediaStreamSource(new MediaStream([track]));
    const analyser = this.audio.createAnalyser();
    analyser.fftSize = FFT_SIZE;
    analyser.smoothingTimeConstant = 0.75;
    source.connect(analyser);  // analysed only: the agent's audio plays through its <audio> element
    this.sources[who] = { source, analyser, data: new Uint8Array(analyser.frequencyBinCount) };
  }

  resize() {
    const ratio = window.devicePixelRatio || 1;
    const { width, height } = this.canvas.getBoundingClientRect();
    this.canvas.width = Math.round(width * ratio);
    this.canvas.height = Math.round(height * ratio);
    this.ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    this.size = Math.min(width, height);
  }

  /** Bar targets for this frame from the source that matters in this state. */
  spectrum() {
    const who = this.state === "speaking" ? "agent" : this.state === "listening" ? "user" : null;
    const src = who && this.sources[who];
    const targets = new Float32Array(BARS);
    if (!src || this.still) return targets;
    src.analyser.getByteFrequencyData(src.data);
    // Speech lives in the lower bins; mirror them so the ring is symmetric left to right.
    const useful = Math.floor(src.data.length * 0.6);
    for (let i = 0; i < BARS / 2; i++) {
      const v = src.data[Math.floor((i / (BARS / 2)) * useful)] / 255;
      targets[i] = targets[BARS - 1 - i] = Math.pow(v, 1.4);
    }
    return targets;
  }

  frame(now) {
    requestAnimationFrame(this.frame);
    const { ctx, size } = this;
    if (!size) return;
    const css = getComputedStyle(this.canvas);
    const color = (name) => css.getPropertyValue(name).trim();
    const accent = color("--accent"), text = color("--text"), dim = color("--dim"), line = color("--line");
    const c = size / 2, t = now / 1000;
    const breath = this.still ? 0 : Math.sin(t * 1.6) * 0.5 + 0.5;

    const targets = this.spectrum();
    let energy = 0;
    for (let i = 0; i < BARS; i++) {
      // Rise fast, fall slowly: reads as a voice, not a flicker.
      const k = targets[i] > this.levels[i] ? 0.45 : 0.12;
      this.levels[i] += (targets[i] - this.levels[i]) * k;
      energy += this.levels[i];
    }
    energy /= BARS;

    ctx.clearRect(0, 0, size, size);
    const core = size * (0.2 + 0.012 * breath + 0.06 * energy);
    const ringIn = size * 0.29, ringMax = size * 0.17;
    const ringColor = { speaking: accent, listening: text }[this.state] ?? dim;

    // Glow behind the core while the agent talks.
    if (this.state === "speaking") {
      const glow = ctx.createRadialGradient(c, c, core * 0.6, c, c, core * 2.2);
      glow.addColorStop(0, withAlpha(accent, 0.28 + 0.4 * energy));
      glow.addColorStop(1, withAlpha(accent, 0));
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, size, size);
    }

    // The core: a soft sphere in the text colour.
    const sphere = ctx.createRadialGradient(c - core * 0.35, c - core * 0.4, core * 0.1, c, c, core);
    sphere.addColorStop(0, withAlpha(text, this.state === "off" ? 0.25 : 0.55));
    sphere.addColorStop(1, withAlpha(text, this.state === "off" ? 0.08 : 0.9));
    ctx.fillStyle = sphere;
    ctx.beginPath();
    ctx.arc(c, c, core, 0, Math.PI * 2);
    ctx.fill();

    // The ring of bars.
    ctx.lineCap = "round";
    ctx.lineWidth = Math.max(1.5, size * 0.011);
    for (let i = 0; i < BARS; i++) {
      const a = (i / BARS) * Math.PI * 2 - Math.PI / 2;
      const len = size * 0.012 + ringMax * this.levels[i] + (this.state === "idle" ? size * 0.006 * breath : 0);
      ctx.strokeStyle = this.levels[i] > 0.04 ? ringColor : line;
      ctx.beginPath();
      ctx.moveTo(c + Math.cos(a) * ringIn, c + Math.sin(a) * ringIn);
      ctx.lineTo(c + Math.cos(a) * (ringIn + len), c + Math.sin(a) * (ringIn + len));
      ctx.stroke();
    }

    // Thinking: an arc circling just outside the ring.
    if (this.state === "thinking") {
      const start = this.still ? -Math.PI / 2 : t * 3.2;
      ctx.strokeStyle = text;
      ctx.lineWidth = Math.max(2, size * 0.014);
      ctx.beginPath();
      ctx.arc(c, c, ringIn + ringMax * 0.55, start, start + Math.PI * 0.45);
      ctx.stroke();
    }
  }
}

const LABELS = {
  off: "Not connected",
  idle: "Connected, waiting",
  listening: "Listening to you",
  thinking: "Thinking",
  speaking: "The agent is speaking",
};

/** "#2f6f5e" or "rgb(…)" with an alpha, for gradients. */
function withAlpha(color, alpha) {
  if (color.startsWith("#")) {
    const hex = color.length === 4 ? [...color.slice(1)].map((h) => h + h).join("") : color.slice(1, 7);
    const [r, g, b] = [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16));
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }
  const m = color.match(/\d+(\.\d+)?/g) || [0, 0, 0];
  return `rgba(${m[0]}, ${m[1]}, ${m[2]}, ${alpha})`;
}
