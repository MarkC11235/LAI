/**
 * Voice Engine supporting two crisp modes:
 *   1. PTT (Push-to-Talk): hold mic button / core (or Space in Voice HUD) to record, release to send
 *   2. Toggle: tap/click mic button / core (or Super+Space) once to start, again to stop & send
 *
 * Also handles sentence-chunked streaming TTS via `/api/voice/tts` routed through
 * a Web Audio AnalyserNode so JarvisCore animates to J.A.R.V.I.S.'s actual voice.
 */

import { api } from "../api";
import type { VoiceMode } from "../types";

export interface VoiceCallbacks {
  onListeningChange: (listening: boolean) => void;
  onSpeakingChange: (speaking: boolean) => void;
  onTranscript: (text: string, suspicious?: boolean) => void;
  onStatus: (msg: string) => void;
}

const PCM_WORKLET_CODE = `
class JarvisPcmCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length > 0) {
      this.port.postMessage(input[0].slice(0));
    }
    return true;
  }
}
registerProcessor("jarvis-pcm-capture", JarvisPcmCaptureProcessor);
`;

const ABBREV_RE = /(?:^|\s)(?:Mr|Mrs|Ms|Dr|Prof|Jr|Sr|St|vs|etc|e\.g|i\.e)$/i;
const FILE_EXT_RE = /^(?:py|ts|tsx|js|jsx|json|yaml|yml|md|sh|gguf|wav|mp3|html|css|db|env|txt|com|org|net|io|ai|dev)\b/i;

function isSentenceBoundary(text: string, idx: number): boolean {
  const ch = text[idx];
  if (ch === "\n" || ch === "!" || ch === "?") {
    return idx + 1 >= text.length || /\s/.test(text[idx + 1]);
  }
  if (ch !== ".") return false;
  const next = text[idx + 1] ?? "";
  // Must be followed by whitespace or end-of-string (avoids decimals, URLs, filenames, J.A.R.V.I.S.)
  if (next && !/\s/.test(next)) {
    if (/\d/.test(next) || FILE_EXT_RE.test(text.slice(idx + 1))) return false;
    if (/[A-Za-z]/.test(next)) return false;
  }
  const before = text.slice(Math.max(0, idx - 12), idx);
  if (ABBREV_RE.test(before)) return false;
  // Single-letter initial followed by space and another initial (e.g. "J. A.")
  if (/(?:^|\s)[A-Za-z]$/.test(before) && /^\s+[A-Za-z]\./.test(text.slice(idx + 1, idx + 6))) {
    return false;
  }
  return true;
}

/**
 * Extract the next clean TTS chunk from `buffer` while staying inside `maxChars`.
 * Prevents neural TTS models (especially Chatterbox Turbo) from receiving oversized
 * multi-sentence blocks or broken decimal/filename fragments.
 */
export function extractTtsChunk(
  buffer: string,
  maxChars: number,
  minSentenceChars: number,
  flush: boolean,
): { chunk: string; rest: string } | null {
  const trimmed = buffer.trimStart();
  if (!trimmed) return null;

  // 1. Prefer the first complete sentence boundary within maxChars once >= minSentenceChars
  const scanLimit = Math.min(trimmed.length, maxChars);
  let bestSentenceEnd = -1;
  for (let i = 0; i < scanLimit; i++) {
    if (isSentenceBoundary(trimmed, i)) {
      const end = i + 1;
      if (end >= minSentenceChars || (flush && trimmed.length <= maxChars)) {
        bestSentenceEnd = end;
        break;
      }
      // Remember shorter sentence boundary in case we reach maxChars without another
      bestSentenceEnd = end;
    }
  }
  if (bestSentenceEnd > 0 && (bestSentenceEnd >= minSentenceChars || trimmed.length >= maxChars)) {
    return {
      chunk: trimmed.slice(0, bestSentenceEnd).trim(),
      rest: trimmed.slice(bestSentenceEnd).trimStart(),
    };
  }

  // 2. If buffer exceeds maxChars with no sentence boundary, split on a clause or word boundary
  if (trimmed.length >= maxChars) {
    let clauseEnd = -1;
    for (let i = Math.min(trimmed.length - 1, maxChars); i >= Math.min(40, maxChars - 10); i--) {
      if (",;:—–".includes(trimmed[i]) && (i + 1 >= trimmed.length || /\s/.test(trimmed[i + 1]))) {
        clauseEnd = i + 1;
        break;
      }
    }
    if (clauseEnd > 0) {
      return {
        chunk: trimmed.slice(0, clauseEnd).trim(),
        rest: trimmed.slice(clauseEnd).trimStart(),
      };
    }

    let spaceIdx = trimmed.lastIndexOf(" ", maxChars);
    if (spaceIdx < 24) spaceIdx = maxChars;
    return {
      chunk: trimmed.slice(0, spaceIdx).trim(),
      rest: trimmed.slice(spaceIdx).trimStart(),
    };
  }

  // 3. On flush, emit remaining short tail
  if (flush) {
    return { chunk: trimmed.trim(), rest: "" };
  }
  return null;
}

export class VoiceEngine {
  private callbacks: VoiceCallbacks;
  private audioCtx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private dspEntry: AudioNode | null = null;
  private spectrumBuf: Uint8Array<ArrayBuffer> | null = null;

  // Mic / recorder state (AudioWorklet -> anti-aliased 16 kHz mono PCM WAV)
  private micStream: MediaStream | null = null;
  private micSource: MediaStreamAudioSourceNode | null = null;
  private micAnalyser: AnalyserNode | null = null;
  private micSpectrumBuf: Uint8Array<ArrayBuffer> | null = null;
  private pcmNode: ScriptProcessorNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private workletLoaded = false;
  private silentGain: GainNode | null = null;
  private pcmChunks: Float32Array[] = [];
  private pcmSampleRate = 48000;
  private isListening = false;
  private stopping = false;
  // True while startListening is opening the mic; a release in that window is queued.
  private starting = false;
  private stopRequested = false;
  // Capture timing, shown after each transcription so lost audio can be located.
  private pressedAt = 0;
  private micReadyMs: number | null = null;
  private captureGeneration = 0;
  private stopGraceTimer: number | null = null;
  private mode: VoiceMode = "ptt";

  // Streaming TTS queue
  private ttsEnabled = true;
  private ttsEngine: "jarvis" | "kokoro" | "chatterbox" = "jarvis";
  private ttsVoice = "jarvis";
  private voiceDsp = true;
  private sfxEnabled = true;
  private textBuffer = "";
  private firstChunkSent = false;
  private pendingSentences: string[] = [];
  private currentSource: AudioBufferSourceNode | null = null;
  private playingTts = false;
  private ttsGeneration = 0;

  constructor(callbacks: VoiceCallbacks) {
    this.callbacks = callbacks;
  }

  configure(opts: {
    mode: VoiceMode;
    ttsEnabled: boolean;
    ttsEngine: "jarvis" | "kokoro" | "chatterbox";
    ttsVoice: string;
    voiceDsp: boolean;
    sfxEnabled: boolean;
  }): void {
    this.mode = opts.mode;
    this.ttsEnabled = opts.ttsEnabled;
    this.ttsEngine = opts.ttsEngine;
    this.ttsVoice = opts.ttsVoice;
    this.voiceDsp = opts.voiceDsp;
    this.sfxEnabled = opts.sfxEnabled;
  }

  private ensureAudioContext(): AudioContext {
    if (!this.audioCtx) {
      const Ctx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.audioCtx = new Ctx();
      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 256;
      this.analyser.connect(this.audioCtx.destination);
      this.spectrumBuf = new Uint8Array(this.analyser.frequencyBinCount);

      // Subtle Stark HUD comms DSP chain: clean low-end cut, crisp vocal presence, soft compression
      const highpass = this.audioCtx.createBiquadFilter();
      highpass.type = "highpass";
      highpass.frequency.value = 110;

      const presence = this.audioCtx.createBiquadFilter();
      presence.type = "peaking";
      presence.frequency.value = 2800;
      presence.Q.value = 1.1;
      presence.gain.value = 2.6;

      const airRoll = this.audioCtx.createBiquadFilter();
      airRoll.type = "lowpass";
      airRoll.frequency.value = 8800;

      const comp = this.audioCtx.createDynamicsCompressor();
      comp.threshold.value = -18;
      comp.ratio.value = 3.2;
      comp.attack.value = 0.005;
      comp.release.value = 0.14;

      highpass.connect(presence);
      presence.connect(airRoll);
      airRoll.connect(comp);
      comp.connect(this.analyser);
      this.dspEntry = highpass;
    }
    // Mobile browsers leave the context "suspended" or (Safari) "interrupted" after
    // backgrounding, a call, or other apps' audio; nothing is captured until it resumes.
    if (this.audioCtx.state !== "running" && this.audioCtx.state !== "closed") {
      void this.audioCtx.resume();
    }
    return this.audioCtx;
  }

  playSfx(kind: "listen" | "tool" | "ready"): void {
    if (!this.sfxEnabled) return;
    try {
      const ctx = this.ensureAudioContext();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.connect(gain);
      gain.connect(ctx.destination);
      const now = ctx.currentTime;

      const presets: Record<typeof kind, [number, number, number]> = {
        listen: [660, 780, 0.08],
        tool: [420, 560, 0.07],
        ready: [600, 920, 0.12],
      };
      const [f0, f1, dur] = presets[kind];
      osc.type = "sine";
      osc.frequency.setValueAtTime(f0, now);
      osc.frequency.exponentialRampToValueAtTime(f1, now + dur);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.exponentialRampToValueAtTime(0.06, now + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);
      osc.start(now);
      osc.stop(now + dur + 0.01);
    } catch {
      /* ignore autoplay restriction */
    }
  }

  getAudioLevel(): number {
    const spec = this.getSpectrum();
    if (!spec) return 0;
    let sum = 0;
    const count = Math.min(32, spec.length);
    for (let i = 0; i < count; i++) sum += spec[i];
    return sum / (count * 255);
  }

  getSpectrum(): Uint8Array | null {
    if (this.playingTts && this.analyser && this.spectrumBuf) {
      this.analyser.getByteFrequencyData(this.spectrumBuf);
      return this.spectrumBuf;
    }
    if (this.isListening && this.micAnalyser && this.micSpectrumBuf) {
      this.micAnalyser.getByteFrequencyData(this.micSpectrumBuf);
      return this.micSpectrumBuf;
    }
    return null;
  }

  // --- Microphone (PTT Hold & Toggle, direct 16 kHz mono PCM WAV) -----------

  private async ensureMic(): Promise<MediaStream> {
    if (this.micStream && this.micStream.active && this.micSource) return this.micStream;
    this.micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const ctx = this.ensureAudioContext();
    this.pcmSampleRate = ctx.sampleRate || 48000;
    const src = ctx.createMediaStreamSource(this.micStream);
    this.micSource = src;
    this.micAnalyser = ctx.createAnalyser();
    this.micAnalyser.fftSize = 256;
    src.connect(this.micAnalyser);
    this.micSpectrumBuf = new Uint8Array(this.micAnalyser.frequencyBinCount);
    return this.micStream;
  }

  private static mergeChunks(chunks: Float32Array[]): Float32Array {
    let totalLen = 0;
    for (const c of chunks) totalLen += c.length;
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    return merged;
  }

  /**
   * Trim dead leading/trailing silence, reject pure room-noise clips, and pad the tail
   * generously so soft-ending syllables and final consonants are never clipped by Whisper.
   */
  private static trimAndGateSilence(
    pcm16k: Float32Array,
    sampleRate = 16000,
    peakGate = 0.012,
    tailThreshold = 0.0045,
    leadPadMs = 220,
    trailPadMs = 450,
    appendSilenceMs = 350,
  ): Float32Array | null {
    if (pcm16k.length === 0) return null;
    let sumSq = 0;
    let peak = 0;
    let firstActive = -1;
    let lastActive = -1;
    for (let i = 0; i < pcm16k.length; i++) {
      const a = Math.abs(pcm16k[i]);
      sumSq += pcm16k[i] * pcm16k[i];
      if (a > peak) peak = a;
      if (a >= tailThreshold) {
        if (firstActive === -1) firstActive = i;
        lastActive = i;
      }
    }
    const rms = Math.sqrt(sumSq / pcm16k.length);
    if (firstActive === -1 || peak < peakGate || rms < 0.0022) {
      return null;
    }
    const leadPad = Math.floor((sampleRate * leadPadMs) / 1000);
    const trailPad = Math.floor((sampleRate * trailPadMs) / 1000);
    const start = Math.max(0, firstActive - leadPad);
    const end = Math.min(pcm16k.length, lastActive + trailPad + 1);
    const core = pcm16k.subarray(start, end);
    const appendSamples = Math.floor((sampleRate * appendSilenceMs) / 1000);
    if (appendSamples <= 0) return core;
    const padded = new Float32Array(core.length + appendSamples);
    padded.set(core, 0);
    return padded;
  }

  private static async resampleTo16k(merged: Float32Array, srcRate: number): Promise<Float32Array> {
    const targetRate = 16000;
    if (srcRate === targetRate || merged.length === 0) return merged;
    const targetLen = Math.max(1, Math.round((merged.length * targetRate) / srcRate));
    // Prefer OfflineAudioContext for proper anti-aliased resampling
    if (typeof OfflineAudioContext !== "undefined") {
      try {
        const offline = new OfflineAudioContext(1, targetLen, targetRate);
        const buf = offline.createBuffer(1, merged.length, srcRate);
        buf.getChannelData(0).set(merged);
        const src = offline.createBufferSource();
        src.buffer = buf;
        src.connect(offline.destination);
        src.start(0);
        const rendered = await offline.startRendering();
        return rendered.getChannelData(0);
      } catch {
        /* fall back to linear interpolation below */
      }
    }
    const ratio = srcRate / targetRate;
    const out = new Float32Array(targetLen);
    for (let i = 0; i < targetLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = merged[idx] ?? 0;
      const s1 = merged[Math.min(merged.length - 1, idx + 1)] ?? s0;
      out[i] = s0 + (s1 - s0) * frac;
    }
    return out;
  }

  private static encodeWavPcm16(samples: Float32Array, sampleRate = 16000): Blob {
    const pcm = new Int16Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
      const sample = Math.max(-1, Math.min(1, samples[i]));
      pcm[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
    }

    const dataBytes = pcm.byteLength;
    const buf = new ArrayBuffer(44 + dataBytes);
    const view = new DataView(buf);
    const writeStr = (pos: number, s: string) => {
      for (let i = 0; i < s.length; i++) view.setUint8(pos + i, s.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + dataBytes, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true); // PCM chunk size
    view.setUint16(20, 1, true); // PCM format
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true); // byte rate
    view.setUint16(32, 2, true); // block align
    view.setUint16(34, 16, true); // 16-bit
    writeStr(36, "data");
    view.setUint32(40, dataBytes, true);
    new Uint8Array(buf, 44).set(new Uint8Array(pcm.buffer));
    return new Blob([buf], { type: "audio/wav" });
  }

  private detachPcmCapture(): void {
    if (this.workletNode) {
      this.workletNode.port.onmessage = null;
      try {
        this.workletNode.disconnect();
      } catch {
        /* ignore */
      }
      this.workletNode = null;
    }
    if (this.pcmNode) {
      this.pcmNode.onaudioprocess = null;
      try {
        this.pcmNode.disconnect();
      } catch {
        /* ignore */
      }
      this.pcmNode = null;
    }
    if (this.silentGain) {
      try {
        this.silentGain.disconnect();
      } catch {
        /* ignore */
      }
      this.silentGain = null;
    }
  }

  async toggleListening(): Promise<void> {
    if (this.starting) {
      this.stopRequested = true;
      return;
    }
    if (this.isListening && !this.stopping) {
      await this.stopRecordingAndTranscribe();
    } else {
      await this.startListening();
    }
  }

  async startListening(): Promise<void> {
    if (this.starting || (this.isListening && !this.stopping)) return;
    if (this.stopGraceTimer !== null) {
      window.clearTimeout(this.stopGraceTimer);
      this.stopGraceTimer = null;
    }
    this.stopping = false;
    this.starting = true;
    this.stopRequested = false;
    this.captureGeneration += 1;
    this.pressedAt = performance.now();
    this.micReadyMs = null;
    this.interruptSpeech();
    this.callbacks.onStatus("Opening mic...");
    try {
      await this.ensureMic();
      const ctx = this.ensureAudioContext();
      if (ctx.state !== "running") {
        try {
          await ctx.resume();
        } catch {
          /* resume needs a user gesture on some browsers; the press usually counts */
        }
      }
      this.pcmSampleRate = ctx.sampleRate || 48000;
      this.pcmChunks = [];
      this.detachPcmCapture();

      const gain = ctx.createGain();
      gain.gain.value = 0;

      // Prefer AudioWorkletNode (off main thread, zero frame drops on long speech);
      // fall back to ScriptProcessorNode only when AudioWorklet is unavailable.
      let attachedWorklet = false;
      if (ctx.audioWorklet && typeof AudioWorkletNode !== "undefined") {
        try {
          if (!this.workletLoaded) {
            const blobUrl = URL.createObjectURL(
              new Blob([PCM_WORKLET_CODE], { type: "application/javascript" }),
            );
            try {
              await ctx.audioWorklet.addModule(blobUrl);
              this.workletLoaded = true;
            } finally {
              URL.revokeObjectURL(blobUrl);
            }
          }
          const node = new AudioWorkletNode(ctx, "jarvis-pcm-capture", {
            numberOfInputs: 1,
            numberOfOutputs: 1,
            channelCount: 1,
          });
          node.port.onmessage = (ev: MessageEvent<Float32Array>) => {
            if (!this.isListening) return;
            if (ev.data && ev.data.length > 0) {
              this.onFirstFrame();
              this.pcmChunks.push(ev.data);
            }
          };
          this.micSource!.connect(node);
          node.connect(gain);
          gain.connect(ctx.destination);
          this.workletNode = node;
          this.silentGain = gain;
          attachedWorklet = true;
        } catch {
          attachedWorklet = false;
        }
      }

      if (!attachedWorklet) {
        const proc = ctx.createScriptProcessor(2048, 1, 1);
        proc.onaudioprocess = (ev) => {
          if (!this.isListening) return;
          const input = ev.inputBuffer.getChannelData(0);
          this.onFirstFrame();
          this.pcmChunks.push(new Float32Array(input));
        };
        this.micSource!.connect(proc);
        proc.connect(gain);
        gain.connect(ctx.destination);
        this.pcmNode = proc;
        this.silentGain = gain;
      }

      // The "listening" state and chime wait for the first captured frame (onFirstFrame),
      // so they mean "speak now" rather than "the button was pressed".
      this.isListening = true;
      this.starting = false;
      if (this.stopRequested) {
        // Released while the mic was still opening
        this.stopRequested = false;
        await this.stopRecordingAndTranscribe();
      }
    } catch (err) {
      this.starting = false;
      this.stopRequested = false;
      this.callbacks.onStatus(`Mic unavailable: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  private onFirstFrame(): void {
    if (this.micReadyMs !== null) return;
    this.micReadyMs = Math.round(performance.now() - this.pressedAt);
    if (this.stopping) return;
    this.playSfx("listen");
    this.callbacks.onListeningChange(true);
    this.callbacks.onStatus("");
  }

  async stopRecordingAndTranscribe(): Promise<void> {
    if (this.starting) {
      this.stopRequested = true;
      return;
    }
    if (!this.isListening || this.stopping) return;
    this.stopping = true;
    const gen = this.captureGeneration;
    // Immediately reflect button release in UI while keeping the AudioWorklet attached
    // for 320 ms to catch the final syllable and drain queued audio worklet frames.
    this.callbacks.onListeningChange(false);
    this.callbacks.onStatus("Finishing...");

    await new Promise<void>((resolve) => {
      this.stopGraceTimer = window.setTimeout(() => {
        this.stopGraceTimer = null;
        resolve();
      }, 320);
    });

    if (gen !== this.captureGeneration) {
      // A fresh recording started or engine was disposed during the tail grace window
      return;
    }

    this.isListening = false;
    this.stopping = false;
    this.detachPcmCapture();

    const chunks = this.pcmChunks;
    this.pcmChunks = [];
    let totalSamples = 0;
    for (const c of chunks) totalSamples += c.length;
    // Ignore accidental sub-150ms clicks (note: grace window adds ~320ms, so speech gate below handles noise)
    if (totalSamples < Math.floor(this.pcmSampleRate * 0.15)) {
      this.callbacks.onStatus("");
      return;
    }

    try {
      this.callbacks.onStatus("Transcribing...");
      const merged = VoiceEngine.mergeChunks(chunks);
      const resampled = await VoiceEngine.resampleTo16k(merged, this.pcmSampleRate);
      const trimmed = VoiceEngine.trimAndGateSilence(resampled, 16000);
      if (!trimmed || trimmed.length < 1600) {
        this.callbacks.onStatus("No speech detected");
        return;
      }
      const wavBlob = VoiceEngine.encodeWavPcm16(trimmed, 16000);
      const { text, suspicious, elapsed_ms } = await api.transcribe(wavBlob, "speech.wav");
      // Captured vs. sent audio and mic start-up delay locate lost words: a short capture
      // or a slow mic means the browser missed speech; a full capture means Whisper did.
      const capturedS = (totalSamples / this.pcmSampleRate).toFixed(1);
      const sentS = (trimmed.length / 16000).toFixed(1);
      const micMs = this.micReadyMs ?? 0;
      const timing = `heard ${capturedS}s, sent ${sentS}s, mic ready after ${micMs} ms`;
      if (suspicious) {
        this.callbacks.onStatus(`Transcript looked noisy — placed in composer for review (${timing})`);
      } else {
        const stt = elapsed_ms ? `Transcribed in ${(elapsed_ms / 1000).toFixed(2)}s · ` : "";
        this.callbacks.onStatus(`${stt}${timing}`);
      }
      if (text) {
        this.callbacks.onTranscript(text, Boolean(suspicious));
      } else {
        this.callbacks.onStatus(`Didn't catch any words — nothing sent (${timing})`);
      }
    } catch (err) {
      this.callbacks.onStatus(`STT error: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  // --- Sentence-Chunked Streaming TTS ---------------------------------------

  private ttsMaxChunkChars(): number {
    return this.ttsEngine === "chatterbox" ? 130 : 240;
  }

  private drainTextBuffer(flush: boolean): void {
    const maxChars = this.ttsMaxChunkChars();
    while (true) {
      const minSentence = this.firstChunkSent ? 42 : 26;
      const next = extractTtsChunk(this.textBuffer, maxChars, minSentence, flush);
      if (!next) break;
      this.textBuffer = next.rest;
      if (next.chunk) {
        this.firstChunkSent = true;
        this.enqueueSentence(next.chunk);
      }
      if (!this.textBuffer) break;
    }
  }

  feedStreamDelta(delta: string): void {
    if (!this.ttsEnabled) return;
    this.textBuffer += delta;
    const fenceCount = (this.textBuffer.match(/```/g) || []).length;
    if (fenceCount % 2 === 1) return;
    this.drainTextBuffer(false);
  }

  flushStream(): void {
    if (!this.ttsEnabled) {
      this.textBuffer = "";
      this.firstChunkSent = false;
      return;
    }
    this.drainTextBuffer(true);
    this.textBuffer = "";
    this.firstChunkSent = false;
  }

  /** Speak a standalone proactive notification (e.g. coding session debrief) without interrupting mic capture. */
  speakText(text: string): void {
    if (!this.ttsEnabled || this.isListening) return;
    const cleaned = text.replace(/```[\s\S]*?```/g, "").trim();
    if (!cleaned) return;
    this.feedStreamDelta(cleaned);
    this.flushStream();
  }

  private fetchSentence(sentence: string): Promise<ArrayBuffer | null> {
    return api
      .synthesize(sentence, this.ttsEngine, this.ttsVoice)
      .then((buf) => (buf.byteLength > 100 ? buf : null))
      .catch(() => null);
  }

  private enqueueSentence(sentence: string): void {
    const gen = this.ttsGeneration;
    this.pendingSentences.push(sentence);
    if (!this.playingTts) {
      void this.drainTtsQueue(gen);
    }
  }

  private async drainTtsQueue(gen: number): Promise<void> {
    if (this.playingTts) return;
    this.playingTts = true;
    this.callbacks.onSpeakingChange(true);

    try {
      // Keep at most ONE /api/voice/tts HTTP request in flight at a time (1-ahead
      // pipelining while playing the current clip) so Chromium's 6-connection
      // HTTP/1.1 pool is never starved when buttons are clicked.
      let inFlight: Promise<ArrayBuffer | null> | null =
        this.pendingSentences.length > 0
          ? this.fetchSentence(this.pendingSentences.shift()!)
          : null;

      while (inFlight && gen === this.ttsGeneration) {
        const audioData = await inFlight;
        if (gen !== this.ttsGeneration) break;

        inFlight =
          this.pendingSentences.length > 0
            ? this.fetchSentence(this.pendingSentences.shift()!)
            : null;

        if (audioData) {
          await this.playAudioBuffer(audioData, gen);
        }

        if (!inFlight && this.pendingSentences.length > 0 && gen === this.ttsGeneration) {
          inFlight = this.fetchSentence(this.pendingSentences.shift()!);
        }
      }
    } finally {
      if (gen === this.ttsGeneration) {
        this.playingTts = false;
        this.callbacks.onSpeakingChange(false);
      }
    }
  }

  private async playAudioBuffer(data: ArrayBuffer, gen: number): Promise<void> {
    const ctx = this.ensureAudioContext();
    const decoded = await ctx.decodeAudioData(data.slice(0));
    if (gen !== this.ttsGeneration) return;

    await new Promise<void>((resolve) => {
      const src = ctx.createBufferSource();
      src.buffer = decoded;
      src.connect(this.voiceDsp && this.dspEntry ? this.dspEntry : this.analyser!);
      this.currentSource = src;
      src.onended = () => {
        if (this.currentSource === src) this.currentSource = null;
        resolve();
      };
      src.start(0);
    });
  }

  interruptSpeech(): void {
    this.ttsGeneration += 1;
    this.textBuffer = "";
    this.firstChunkSent = false;
    this.pendingSentences = [];
    if (this.currentSource) {
      try {
        this.currentSource.stop();
      } catch {
        /* already stopped */
      }
      this.currentSource = null;
    }
    if (this.playingTts) {
      this.playingTts = false;
      this.callbacks.onSpeakingChange(false);
    }
  }

  dispose(): void {
    this.captureGeneration += 1;
    if (this.stopGraceTimer !== null) {
      window.clearTimeout(this.stopGraceTimer);
      this.stopGraceTimer = null;
    }
    this.isListening = false;
    this.stopping = false;
    this.starting = false;
    this.stopRequested = false;
    this.interruptSpeech();
    this.detachPcmCapture();
    if (this.micStream) {
      for (const track of this.micStream.getTracks()) track.stop();
      this.micStream = null;
      this.micSource = null;
    }
  }
}
