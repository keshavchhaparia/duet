// A browser voice call to a flow agent's saved version, for the builder's Talk view: the same call the /call
// page makes (/api/offer?flow=), shown as a transcript instead of an orb. Tools answer from their mocks, as on
// every call (DUET_FLOW_TOOLS, voice/call.py).
const PIPECAT = "https://cdn.jsdelivr.net/npm/@pipecat-ai/client-js@1.13.1/+esm";
const PIPECAT_WEBRTC = "https://cdn.jsdelivr.net/npm/@pipecat-ai/small-webrtc-transport@1.10.8/+esm";

export class VoiceCall {
  /** ``on``: {status(text), line(role, text, key), engine(event), ended()}. A line with the same key replaces the one before
   * (the agent's sentence grows as it is spoken). */
  constructor(agentId, on) {
    Object.assign(this, { agentId, on });
    this.client = null;
    this.turn = 0;   // which agent reply the spoken pieces belong to
  }

  get live() { return Boolean(this.client); }

  async start() {
    this.on.status("Connecting...");
    const [{ PipecatClient }, { SmallWebRTCTransport }] = await Promise.all([import(PIPECAT), import(PIPECAT_WEBRTC)]);
    this.audio ||= document.body.appendChild(Object.assign(document.createElement("audio"), { autoplay: true, hidden: true }));
    let segments = null, key = "";
    this.client = new PipecatClient({
      transport: new SmallWebRTCTransport(), enableMic: true, enableCam: false,
      callbacks: {
        onBotReady: () => this.on.status("Listening"),
        onTrackStarted: (track, who) => { if (track.kind === "audio" && !who?.local) this.audio.srcObject = new MediaStream([track]); },
        onUserTranscript: ({ text, final }) => {
          if (!final) return this.on.status("Hearing you...");
          this.on.status("Listening");
          this.on.line("user", text, `u${this.turn++}`);
        },
        // The same sentence arrives more than once as it is spoken: one text per segment (as the embed does).
        onBotOutput: (d) => {
          if (d.spoken === false || d.will_be_spoken === false || d.aggregated_by === "word") return;
          // One line for the whole reply, though something may be heard in the middle of it that does not stop it.
          if (!segments) { segments = new Map(); key = `a${this.turn++}`; }
          segments.set(d.segment_id ?? segments.size, d.text);
          this.on.line("agent", [...segments.values()].join(" ").replace(/\s+/g, " ").trim(), key);
        },
        onServerMessage: (data) => { if (data?.type === "engine") this.on.engine(data); },
        onBotStoppedSpeaking: () => { segments = null; },
        onDisconnected: () => this.stopped(),
        onError: (e) => this.on.status(String(e?.data?.message || e?.message || e)),
      },
    });
    try {
      await this.client.connect({ webrtcRequestParams: { endpoint: `/api/offer?flow=${encodeURIComponent(this.agentId)}&watch=1` } });
    } catch (e) {
      this.client = null;
      this.on.status("");
      throw e;
    }
  }

  stop() { this.client?.disconnect(); }

  stopped() {
    if (!this.client) return;
    this.client = null;
    this.on.status("");
    this.on.ended();
  }
}
