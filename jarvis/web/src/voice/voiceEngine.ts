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
  onTranscript: (text: string) => void;
  onStatus: (msg: string) => void;
}

export class VoiceEngine {
  private callbacks: VoiceCallbacks;
  private audioCtx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private dspEntry: AudioNode | null = null;
  private spectrumBuf: Uint8Array<ArrayBuffer> | null = null;

  // Mic / recorder state (direct 16 kHz mono PCM WAV capture skips MediaRecorder flush & ffmpeg)
  private micStream: MediaStream | null = null;
  private micSource: MediaStreamAudioSourceNode | null = null;
  private micAnalyser: AnalyserNode | null = null;
  private micSpectrumBuf: Uint8Array<ArrayBuffer> | null = null;
  private pcmNode: ScriptProcessorNode | null = null;
  private silentGain: GainNode | null = null;
  private pcmChunks: Float32Array[] = [];
  private pcmSampleRate = 48000;
  private isListening = false;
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
    if (this.audioCtx.state === "suspended") {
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

  private static encodeWav16k(chunks: Float32Array[], srcRate: number): Blob {
    let totalLen = 0;
    for (const c of chunks) totalLen += c.length;
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }

    const targetRate = 16000;
    const ratio = srcRate / targetRate;
    const outLen = Math.max(1, Math.floor(merged.length / ratio));
    const pcm = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(merged.length, Math.floor((i + 1) * ratio));
      let sum = 0;
      let count = 0;
      for (let j = start; j < end; j++) {
        sum += merged[j];
        count++;
      }
      const sample = Math.max(-1, Math.min(1, count > 0 ? sum / count : merged[start] ?? 0));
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
    view.setUint32(24, targetRate, true);
    view.setUint32(28, targetRate * 2, true); // byte rate
    view.setUint16(32, 2, true); // block align
    view.setUint16(34, 16, true); // 16-bit
    writeStr(36, "data");
    view.setUint32(40, dataBytes, true);
    new Uint8Array(buf, 44).set(new Uint8Array(pcm.buffer));
    return new Blob([buf], { type: "audio/wav" });
  }

  private detachPcmCapture(): void {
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
    if (this.isListening) {
      await this.stopRecordingAndTranscribe();
    } else {
      await this.startListening();
    }
  }

  async startListening(): Promise<void> {
    if (this.isListening) return;
    this.interruptSpeech();
    try {
      await this.ensureMic();
      const ctx = this.ensureAudioContext();
      this.pcmSampleRate = ctx.sampleRate || 48000;
      this.pcmChunks = [];
      this.detachPcmCapture();

      // Direct PCM tap -> 16 kHz mono WAV on release (skips MediaRecorder & ffmpeg)
      const proc = ctx.createScriptProcessor(2048, 1, 1);
      const gain = ctx.createGain();
      gain.gain.value = 0;
      proc.onaudioprocess = (ev) => {
        if (!this.isListening) return;
        const input = ev.inputBuffer.getChannelData(0);
        this.pcmChunks.push(new Float32Array(input));
      };
      this.micSource!.connect(proc);
      proc.connect(gain);
      gain.connect(ctx.destination);
      this.pcmNode = proc;
      this.silentGain = gain;

      this.isListening = true;
      this.playSfx("listen");
      this.callbacks.onListeningChange(true);
    } catch (err) {
      this.callbacks.onStatus(`Mic unavailable: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  async stopRecordingAndTranscribe(): Promise<void> {
    if (!this.isListening) return;
    this.isListening = false;
    this.callbacks.onListeningChange(false);
    this.detachPcmCapture();

    const chunks = this.pcmChunks;
    this.pcmChunks = [];
    let totalSamples = 0;
    for (const c of chunks) totalSamples += c.length;
    // Ignore accidental sub-150ms clicks
    if (totalSamples < Math.floor(this.pcmSampleRate * 0.15)) return;

    const wavBlob = VoiceEngine.encodeWav16k(chunks, this.pcmSampleRate);
    try {
      this.callbacks.onStatus("Transcribing...");
      const { text, elapsed_ms } = await api.transcribe(wavBlob, "speech.wav");
      this.callbacks.onStatus(elapsed_ms ? `Transcribed in ${(elapsed_ms / 1000).toFixed(2)}s` : "");
      if (text) this.callbacks.onTranscript(text);
    } catch (err) {
      this.callbacks.onStatus(`STT error: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  // --- Sentence-Chunked Streaming TTS ---------------------------------------

  feedStreamDelta(delta: string): void {
    if (!this.ttsEnabled) return;
    this.textBuffer += delta;
    const fenceCount = (this.textBuffer.match(/```/g) || []).length;
    if (fenceCount % 2 === 1) return;

    // Balanced chunking so chunk #1 plays long enough (~3s) for chunk #2 to finish
    // synthesizing ahead of playback (eliminates mid-reply pauses).
    // 1. Flush at a complete sentence boundary once we have >= 48 chars.
    const sentenceMatch = this.textBuffer.match(/^([\s\S]*?[.!?\n])(?:\s+|$)/);
    if (sentenceMatch && sentenceMatch[1].trim().length >= 48) {
      const sentence = sentenceMatch[1].trim();
      this.textBuffer = this.textBuffer.slice(sentenceMatch[0].length);
      this.firstChunkSent = true;
      this.enqueueSentence(sentence);
      return;
    }

    // 2. If a single sentence runs long (>= 95 chars), split cleanly at the next clause
    //    so Chatterbox Turbo stays in its short-utterance sweet spot with zero drift.
    if (this.textBuffer.length >= 95) {
      const clauseMatch = this.textBuffer.match(/^([\s\S]{45,115}?[,;:—])(?:\s+|$)/);
      if (clauseMatch) {
        const piece = clauseMatch[1].trim();
        this.textBuffer = this.textBuffer.slice(clauseMatch[0].length);
        this.firstChunkSent = true;
        this.enqueueSentence(piece);
      }
    }
  }

  flushStream(): void {
    if (!this.ttsEnabled) {
      this.textBuffer = "";
      this.firstChunkSent = false;
      return;
    }
    const rem = this.textBuffer.trim();
    this.textBuffer = "";
    this.firstChunkSent = false;
    if (rem) this.enqueueSentence(rem);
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
    this.interruptSpeech();
    this.detachPcmCapture();
    if (this.micStream) {
      for (const track of this.micStream.getTracks()) track.stop();
      this.micStream = null;
      this.micSource = null;
    }
  }
}
