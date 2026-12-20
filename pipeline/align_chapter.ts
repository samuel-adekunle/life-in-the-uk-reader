#!/usr/bin/env bun
/** Forced word-level alignment for Life in the UK audiobook chapters using gemini-3.5-transcribe. */

import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { parseArgs as nodeParseArgs } from "node:util";
import { GoogleGenAI } from "@google/genai";

export const REPO_ROOT = path.resolve(import.meta.dir, "..");
export const WORK_ROOT = path.join(REPO_ROOT, "work");
export const PUBLIC_DATA_DIR = path.join(REPO_ROOT, "public", "data");
export const ALIGN_CACHE_ROOT = path.join(WORK_ROOT, "align_cache");
export const KEY_FILE = path.join(os.homedir(), ".config", "gemini", "api-key");

export const DEFAULT_BLOCKS_JSON = path.join(WORK_ROOT, "chapter1_blocks.json");
export const DEFAULT_CHUNKS_JSON = path.join(WORK_ROOT, "chapter1_chunks.json");
export const DEFAULT_WAV_CACHE = path.join(WORK_ROOT, "tts_cache");
export const DEFAULT_AUDIO_FILE = path.join(REPO_ROOT, "audio_out", "chapter1.mp3");

export const SAMPLE_RATE = 24000;
export const CHAPTER_PAUSE_FRAMES = Math.trunc((SAMPLE_RATE * 1200) / 1000);
export const SUBCHUNK_PAUSE_FRAMES = Math.trunc((SAMPLE_RATE * 450) / 1000);

const ABBREV_RE = /\b(?:St|Dr|Mr|Mrs|Ms|Prof|Rev|No|e\.g|i\.e|R\.A|etc)\.$/i;
const SENTENCE_SPLIT_RE = /([.!?]["’”)]?)(\s+)(?=[A-Z‘“"'(0-9])/g;
const WORD_RE = /\S+/g;
const RETRY_IN_RE = /retry in (?:(\d+)m)?([0-9.]+)s/i;

export const AUDIO_TOKENS_PER_SEC = 32.0;
export const TPM_LIMIT_BUDGET = 9000.0;
export const TPM_WINDOW_SEC = 62.0;
export const MAX_SEGMENT_SEC = 250.0;
const TRANSCRIBE_MODEL = "gemini-3.5-transcribe";

export interface WavData {
  channels: number;
  sampleWidth: number;
  sampleRate: number;
  numFrames: number;
  pcmData: Uint8Array;
}

export interface WordTiming {
  text: string;
  norm: string;
  start: number;
  end: number;
}

export interface RawBlock {
  index: number;
  chapter_index: number;
  chapter_title: string;
  tag: string;
  text: string;
  words?: number;
}

export interface ChunkSpec {
  chunk_id: string;
  chunk_index?: number;
  chapter_index?: number;
  chapter_title?: string;
  is_chapter_start: boolean;
  block_indices: number[];
}

export interface ChunkOffset {
  chunk_id: string;
  wav_path: string;
  start: number;
  end: number;
  duration: number;
}

export interface AlignedChapter {
  index: number;
  title: string;
  start: number;
  end: number;
  blockIndex: number;
}

export interface AlignedBlock {
  index: number;
  chapterIndex: number;
  tag: string;
  text: string;
  start: number;
  end: number;
  sentences: Array<[number, number, number, number]>;
  words: Array<[number, number, number, number]>;
}

export interface ReaderDoc {
  id: string;
  title: string;
  audioUrl: string;
  duration: number;
  chapters: AlignedChapter[];
  blocks: AlignedBlock[];
}

export interface ChunkAlignmentStat {
  chunk_id: string;
  ref_words: number;
  asr_words: number;
  matched: number;
  match_rate: number;
}

export interface AlignmentStats {
  total_ref_words: number;
  total_matched: number;
  overall_match_pct: number;
  duration: number;
  per_chunk: ChunkAlignmentStat[];
}

export interface ChapterRegistryEntry {
  id: string;
  title: string;
  dataUrl: string;
  audioUrl: string;
  m4bUrl?: string;
  m4bFilename?: string;
}

export interface TranscribeAnnotationLike {
  type?: string;
  text?: string;
  start_offset?: unknown;
  end_offset?: unknown;
}

export interface TranscribeStepLike {
  type?: string;
  content?: ReadonlyArray<{
    type?: string;
    annotations?: ReadonlyArray<TranscribeAnnotationLike>;
  }>;
}

export interface TranscribeResponseLike {
  steps?: TranscribeStepLike[];
  output_text?: string | null;
}

export interface AlignGenAIClient {
  files: {
    upload(params: {
      file: string;
      config?: { mimeType?: string };
    }): Promise<{ uri?: string; mimeType?: string; name?: string }>;
    delete(params: { name: string }): Promise<unknown>;
  };
  interactions: {
    create(
      params: {
        model: string;
        input: Array<{ type: "audio"; uri: string; mime_type: string }>;
        generation_config: {
          transcription_config: {
            language_codes: string[];
            mode: { type: "verbatim"; timestamp_granularities: string[] };
          };
        };
        store: boolean;
      },
      options?: { timeout_ms?: number; retries?: { strategy: "none" } },
    ): Promise<TranscribeResponseLike>;
  };
}

export interface MatchingBlock {
  a: number;
  b: number;
  size: number;
}

export interface AlignCliOptions {
  chapterId: string;
  blocksJson: string;
  chunksJson: string;
  wavCacheDir: string;
  audioFile: string;
  m4bFilename: string;
  outJson: string;
  workers: number;
  maxChunks: number;
  help: boolean;
}

export type SleepFn = (seconds: number) => Promise<void>;
export type FfmpegRunner = (args: string[]) => void;

function round3(value: number): number {
  return Math.round(value * 1000) / 1000;
}

function round1(value: number): number {
  return Math.round(value * 10) / 10;
}

function defaultSleep(seconds: number): Promise<void> {
  return Bun.sleep(Math.max(0, Math.round(seconds * 1000)));
}

function defaultRunFfmpeg(args: string[]): void {
  const proc = Bun.spawnSync(["ffmpeg", ...args], {
    stdout: "pipe",
    stderr: "pipe",
  });
  if (proc.exitCode !== 0) {
    const stderr = proc.stderr.toString().trim();
    throw new Error(`ffmpeg failed (exit ${proc.exitCode}): ${stderr}`);
  }
}

export function parseWav(buffer: Uint8Array): WavData {
  if (buffer.byteLength < 12) {
    throw new Error("WAV buffer too short (< 12 bytes)");
  }
  const view = new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  const riff = String.fromCharCode(buffer[0] ?? 0, buffer[1] ?? 0, buffer[2] ?? 0, buffer[3] ?? 0);
  const wave = String.fromCharCode(buffer[8] ?? 0, buffer[9] ?? 0, buffer[10] ?? 0, buffer[11] ?? 0);
  if (riff !== "RIFF" || wave !== "WAVE") {
    throw new Error(`Invalid WAV header (expected RIFF/WAVE, got ${riff}/${wave})`);
  }

  let offset = 12;
  let channels = 0;
  let sampleRate = 0;
  let sampleWidth = 0;
  let hasFmt = false;
  let pcmData: Uint8Array | null = null;

  while (offset + 8 <= buffer.byteLength) {
    const chunkId = String.fromCharCode(
      buffer[offset] ?? 0,
      buffer[offset + 1] ?? 0,
      buffer[offset + 2] ?? 0,
      buffer[offset + 3] ?? 0,
    );
    const chunkSize = view.getUint32(offset + 4, true);
    const dataStart = offset + 8;
    const dataEnd = dataStart + chunkSize;
    if (dataEnd > buffer.byteLength) {
      throw new Error(`Truncated WAV chunk "${chunkId}" (expected ${chunkSize} bytes)`);
    }

    if (chunkId === "fmt ") {
      if (chunkSize < 16) {
        throw new Error(`Invalid WAV fmt chunk size (${chunkSize})`);
      }
      const audioFormat = view.getUint16(dataStart, true);
      if (audioFormat !== 1) {
        throw new Error(`Unsupported WAV audio format (${audioFormat}, expected PCM=1)`);
      }
      channels = view.getUint16(dataStart + 2, true);
      sampleRate = view.getUint32(dataStart + 4, true);
      const bitsPerSample = view.getUint16(dataStart + 14, true);
      if (bitsPerSample % 8 !== 0 || bitsPerSample === 0) {
        throw new Error(`Unsupported WAV bitsPerSample (${bitsPerSample})`);
      }
      sampleWidth = bitsPerSample / 8;
      hasFmt = true;
    } else if (chunkId === "data") {
      pcmData = buffer.subarray(dataStart, dataEnd);
    }

    offset = dataEnd + (chunkSize & 1);
  }

  if (!hasFmt || pcmData === null || channels === 0 || sampleRate === 0 || sampleWidth === 0) {
    throw new Error("WAV file missing required fmt or data chunk");
  }

  const frameSize = channels * sampleWidth;
  return {
    channels,
    sampleWidth,
    sampleRate,
    numFrames: Math.floor(pcmData.byteLength / frameSize),
    pcmData,
  };
}

export function encodeWav(params: {
  channels: number;
  sampleWidth: number;
  sampleRate: number;
  pcmData: Uint8Array;
}): Uint8Array {
  const { channels, sampleWidth, sampleRate, pcmData } = params;
  const blockAlign = channels * sampleWidth;
  const byteRate = sampleRate * blockAlign;
  const dataSize = pcmData.byteLength;
  const out = new Uint8Array(44 + dataSize);
  const view = new DataView(out.buffer);

  out.set([0x52, 0x49, 0x46, 0x46], 0); // RIFF
  view.setUint32(4, 36 + dataSize, true);
  out.set([0x57, 0x41, 0x56, 0x45], 8); // WAVE
  out.set([0x66, 0x6d, 0x74, 0x20], 12); // fmt 
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, sampleWidth * 8, true);
  out.set([0x64, 0x61, 0x74, 0x61], 36); // data
  view.setUint32(40, dataSize, true);
  out.set(pcmData, 44);
  return out;
}

export function readWavFile(wavPath: string): WavData {
  return parseWav(fs.readFileSync(wavPath));
}

export class SlidingTPMPacer {
  private readonly limit: number;
  private readonly windowSec: number;
  private readonly nowSec: () => number;
  private readonly sleepFn: SleepFn;
  private readonly events: Array<{ time: number; tokens: number }> = [];

  constructor(
    limit: number = TPM_LIMIT_BUDGET,
    windowSec: number = TPM_WINDOW_SEC,
    nowSec: () => number = () => performance.now() / 1000,
    sleepFn: SleepFn = defaultSleep,
  ) {
    this.limit = limit;
    this.windowSec = windowSec;
    this.nowSec = nowSec;
    this.sleepFn = sleepFn;
  }

  async acquire(estTokens: number): Promise<void> {
    while (true) {
      const now = this.nowSec();
      while (this.events.length > 0 && now - (this.events[0]?.time ?? now) >= this.windowSec) {
        this.events.shift();
      }
      const used = this.events.reduce((acc, ev) => acc + ev.tokens, 0);
      if (this.events.length === 0 || used + estTokens <= this.limit) {
        this.events.push({ time: now, tokens: estTokens });
        return;
      }
      const oldest = this.events[0]?.time ?? now;
      const waitSec = Math.max(0.5, oldest + this.windowSec - now + 0.5);
      await this.sleepFn(waitSec);
    }
  }
}

export function parseRetryAfter(errStr: string): number | null {
  const match = RETRY_IN_RE.exec(errStr);
  if (!match) return null;
  const mins = Number(match[1] ?? "0");
  const secs = Number(match[2] ?? "0");
  const total = mins * 60 + secs;
  return Number.isFinite(total) && total >= 0 ? total : null;
}

export function isPermanentApiError(exc: unknown): boolean {
  if (typeof exc === "object" && exc !== null) {
    const obj = exc as { status?: unknown; statusCode?: unknown };
    const code =
      typeof obj.status === "number"
        ? obj.status
        : typeof obj.statusCode === "number"
          ? obj.statusCode
          : undefined;
    if (code === 400 || code === 401 || code === 403 || code === 404) {
      return true;
    }
  }
  const errStr = exc instanceof Error ? exc.message : String(exc);
  return /(?:^|[^\d])(?:400|401|403|404)(?:\s+(?:bad request|unauthorized|forbidden|not found|invalid|client error)|:)|\bstatus(?:code)?[\s:=]+(?:400|401|403|404)\b|\b(?:INVALID_ARGUMENT|UNAUTHENTICATED|PERMISSION_DENIED|API_KEY_INVALID)\b/i.test(
    errStr,
  );
}

export function writeFileAtomic(filePath: string, content: string | Uint8Array): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tmpPath = `${filePath}.${process.pid}.${crypto.randomUUID()}.tmp`;
  try {
    if (typeof content === "string") {
      fs.writeFileSync(tmpPath, content, "utf-8");
    } else {
      fs.writeFileSync(tmpPath, content);
    }
    fs.renameSync(tmpPath, filePath);
  } catch (err) {
    fs.rmSync(tmpPath, { force: true });
    throw err;
  }
}

export function splitWavAtSilence(
  wavPath: string,
  outDir: string,
  maxSegSec: number = MAX_SEGMENT_SEC,
): Array<{ path: string; offsetSec: number }> {
  const wav = readWavFile(wavPath);
  const { channels, sampleWidth, sampleRate, numFrames, pcmData } = wav;
  const dur = numFrames / sampleRate;
  if (dur <= maxSegSec) {
    return [{ path: wavPath, offsetSec: 0.0 }];
  }
  if (sampleWidth !== 2) {
    throw new Error(`splitWavAtSilence expects 16-bit PCM WAV, got ${sampleWidth * 8}-bit`);
  }

  const view = new DataView(pcmData.buffer, pcmData.byteOffset, pcmData.byteLength);
  const win = Math.trunc(sampleRate * 0.2);
  const step = Math.trunc(sampleRate * 0.05);
  const lo = Math.trunc(numFrames * 0.4);
  const hi = Math.max(lo + step, Math.trunc(numFrames * 0.6) - win);

  let bestPos = Math.floor(numFrames / 2);
  let bestEnergy = Number.POSITIVE_INFINITY;
  for (let pos = lo; pos < hi; pos += step) {
    const end = Math.min(numFrames, pos + win);
    let energy = 0;
    for (let frame = pos; frame < end; frame++) {
      for (let ch = 0; ch < channels; ch++) {
        energy += Math.abs(view.getInt16((frame * channels + ch) * 2, true));
      }
    }
    if (energy < bestEnergy) {
      bestEnergy = energy;
      bestPos = pos + Math.floor(win / 2);
    }
  }

  const splitFrame = bestPos;
  const splitSec = splitFrame / sampleRate;
  const byteSplit = splitFrame * channels * sampleWidth;
  const stem = path.basename(wavPath, path.extname(wavPath));

  const specs: Array<{ offsetSec: number; bytes: Uint8Array }> = [
    { offsetSec: 0.0, bytes: pcmData.subarray(0, byteSplit) },
    { offsetSec: splitSec, bytes: pcmData.subarray(byteSplit) },
  ];

  fs.mkdirSync(outDir, { recursive: true });
  return specs.map((spec, idx) => {
    const segPath = path.join(outDir, `${stem}_part${idx}.wav`);
    const encoded = encodeWav({
      channels,
      sampleWidth,
      sampleRate,
      pcmData: spec.bytes,
    });
    fs.writeFileSync(segPath, encoded);
    return { path: segPath, offsetSec: spec.offsetSec };
  });
}

export function resolveApiKey(env: NodeJS.ProcessEnv = process.env, keyFile: string = KEY_FILE): string {
  const envKey = env.GEMINI_API_KEY?.trim() ?? "";
  if (envKey) return envKey;
  if (fs.existsSync(keyFile) && fs.statSync(keyFile).isFile()) {
    const fileKey = fs.readFileSync(keyFile, "utf-8").trim();
    if (fileKey) return fileKey;
  }
  throw new Error("Gemini API key not found in GEMINI_API_KEY or ~/.config/gemini/api-key");
}

export function createGenAIClient(apiKey: string): AlignGenAIClient {
  const sdk = new GoogleGenAI({
    apiKey,
    httpOptions: {
      apiVersion: "v1beta",
      timeout: 120_000,
      retryOptions: { attempts: 1 },
    },
  });
  return {
    files: {
      upload: (params) => sdk.files.upload(params),
      delete: (params) => sdk.files.delete(params),
    },
    interactions: {
      create: (params, options) =>
        sdk.interactions.create(params, { ...options, retries: { strategy: "none" } }),
    },
  };
}

export function parseOffsetSeconds(val: unknown): number {
  if (val === null || val === undefined) return 0.0;
  let parsed: number;
  if (typeof val === "number") {
    parsed = val;
  } else if (typeof val === "object") {
    const maybe = val as { totalSeconds?: () => number; total_seconds?: () => number };
    if (typeof maybe.totalSeconds === "function") {
      parsed = Number(maybe.totalSeconds());
    } else if (typeof maybe.total_seconds === "function") {
      parsed = Number(maybe.total_seconds());
    } else {
      const s = String(val).trim();
      const numeric = s.endsWith("s") ? s.slice(0, -1) : s;
      parsed = Number.parseFloat(numeric);
    }
  } else {
    const s = String(val).trim();
    const numeric = s.endsWith("s") ? s.slice(0, -1) : s;
    parsed = Number.parseFloat(numeric);
  }
  if (!Number.isFinite(parsed)) {
    throw new Error(`Invalid offset seconds: ${String(val)}`);
  }
  return parsed;
}

export function normalizeWord(token: string): string {
  return token.toLowerCase().replace(/[^a-z0-9]/g, "");
}

export function splitSentences(text: string, tag: string): Array<[number, number]> {
  const n = text.length;
  if (n === 0) return [];
  const startOffset = text.startsWith("• ") ? 2 : 0;
  if (tag.startsWith("h") || text.startsWith("• ") || text.includes("\n")) {
    return [[startOffset, n]];
  }

  const spans: Array<[number, number]> = [];
  let curStart = startOffset;
  for (const match of text.matchAll(SENTENCE_SPLIT_RE)) {
    const matchIndex = match.index ?? 0;
    const punct = match[1] ?? "";
    const space = match[2] ?? "";
    const endPos = matchIndex + punct.length;
    const prefix = text.slice(curStart, endPos);
    if (ABBREV_RE.test(prefix)) continue;
    spans.push([curStart, endPos]);
    curStart = endPos + space.length;
  }
  if (curStart < n) {
    spans.push([curStart, n]);
  }
  return spans.length > 0 ? spans : [[startOffset, n]];
}

export function tokenizeBlockWords(text: string): Array<{ start: number; end: number; norm: string }> {
  const words: Array<{ start: number; end: number; norm: string }> = [];
  for (const match of text.matchAll(WORD_RE)) {
    const raw = match[0];
    if (raw === "•") continue;
    const norm = normalizeWord(raw);
    if (!norm) continue;
    const start = match.index ?? 0;
    words.push({ start, end: start + raw.length, norm });
  }
  return words;
}

export function computeChunkOffsets(chunks: ChunkSpec[], wavCacheDir: string): ChunkOffset[] {
  let curFrames = 0;
  const offsets: ChunkOffset[] = [];

  for (let i = 0; i < chunks.length; i++) {
    const chunk = chunks[i];
    if (!chunk) continue;
    if (i > 0) {
      curFrames += chunk.is_chapter_start ? CHAPTER_PAUSE_FRAMES : SUBCHUNK_PAUSE_FRAMES;
    }
    const wavPath = path.join(wavCacheDir, `${chunk.chunk_id}.wav`);
    if (!fs.existsSync(wavPath) || !fs.statSync(wavPath).isFile()) {
      throw new Error(`Missing chunk WAV: ${wavPath}`);
    }
    const wav = readWavFile(wavPath);
    if (wav.sampleRate !== SAMPLE_RATE || wav.channels !== 1) {
      throw new Error(`Unexpected WAV format in ${wavPath}`);
    }
    const startS = curFrames / SAMPLE_RATE;
    curFrames += wav.numFrames;
    const endS = curFrames / SAMPLE_RATE;
    offsets.push({
      chunk_id: chunk.chunk_id,
      wav_path: wavPath,
      start: startS,
      end: endS,
      duration: endS - startS,
    });
  }

  const totalSec = curFrames / SAMPLE_RATE;
  const masterWav = path.join(wavCacheDir, "master.wav");
  if (fs.existsSync(masterWav) && fs.statSync(masterWav).isFile()) {
    const master = readWavFile(masterWav);
    const masterSec = master.numFrames / master.sampleRate;
    if (Math.abs(totalSec - masterSec) > 0.05) {
      throw new Error(
        `Reconstructed duration ${totalSec.toFixed(3)}s mismatches master.wav ${masterSec.toFixed(3)}s`,
      );
    }
  }
  return offsets;
}

export function extractWordAnnotations(response: TranscribeResponseLike): {
  words: WordTiming[];
  rawCount: number;
} {
  const words: WordTiming[] = [];
  let rawCount = 0;
  let maxStart = 0.0;

  for (const step of response.steps ?? []) {
    for (const content of step.content ?? []) {
      for (const ann of content.annotations ?? []) {
        if (ann.type !== "word_info") continue;
        rawCount += 1;
        const txt = ann.text ?? "";
        const norm = normalizeWord(txt);
        const startS = parseOffsetSeconds(ann.start_offset);
        let endS = parseOffsetSeconds(ann.end_offset);
        if (endS < startS) endS = startS;
        if (startS < maxStart - 1.5) continue;
        maxStart = Math.max(maxStart, startS);
        if (norm) {
          words.push({ text: txt, norm, start: startS, end: endS });
        }
      }
    }
  }
  return { words, rawCount };
}

/** Matches Python difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks(). */
export function getMatchingBlocks(a: string[], b: string[]): MatchingBlock[] {
  const b2j = new Map<string, number[]>();
  for (let j = 0; j < b.length; j++) {
    const token = b[j];
    if (token === undefined) continue;
    let indices = b2j.get(token);
    if (!indices) {
      indices = [];
      b2j.set(token, indices);
    }
    indices.push(j);
  }

  function findLongestMatch(alo: number, ahi: number, blo: number, bhi: number): MatchingBlock {
    let bestI = alo;
    let bestJ = blo;
    let bestSize = 0;
    let j2len = new Map<number, number>();

    for (let i = alo; i < ahi; i++) {
      const token = a[i];
      const nextJ2len = new Map<number, number>();
      const positions = token !== undefined ? b2j.get(token) : undefined;
      if (positions) {
        for (const j of positions) {
          if (j < blo) continue;
          if (j >= bhi) break;
          const k = (j2len.get(j - 1) ?? 0) + 1;
          nextJ2len.set(j, k);
          if (k > bestSize) {
            bestI = i - k + 1;
            bestJ = j - k + 1;
            bestSize = k;
          }
        }
      }
      j2len = nextJ2len;
    }

    return { a: bestI, b: bestJ, size: bestSize };
  }

  const queue: Array<[number, number, number, number]> = [[0, a.length, 0, b.length]];
  const matchingBlocks: MatchingBlock[] = [];

  while (queue.length > 0) {
    const range = queue.pop();
    if (!range) break;
    const [alo, ahi, blo, bhi] = range;
    const match = findLongestMatch(alo, ahi, blo, bhi);
    if (match.size > 0) {
      matchingBlocks.push(match);
      if (alo < match.a && blo < match.b) {
        queue.push([alo, match.a, blo, match.b]);
      }
      if (match.a + match.size < ahi && match.b + match.size < bhi) {
        queue.push([match.a + match.size, ahi, match.b + match.size, bhi]);
      }
    }
  }

  matchingBlocks.sort((x, y) => (x.a !== y.a ? x.a - y.a : x.b !== y.b ? x.b - y.b : x.size - y.size));

  const nonAdjacent: MatchingBlock[] = [];
  let i1 = 0;
  let j1 = 0;
  let k1 = 0;
  for (const blk of matchingBlocks) {
    if (i1 + k1 === blk.a && j1 + k1 === blk.b) {
      k1 += blk.size;
    } else {
      if (k1 > 0) {
        nonAdjacent.push({ a: i1, b: j1, size: k1 });
      }
      i1 = blk.a;
      j1 = blk.b;
      k1 = blk.size;
    }
  }
  if (k1 > 0) {
    nonAdjacent.push({ a: i1, b: j1, size: k1 });
  }
  nonAdjacent.push({ a: a.length, b: b.length, size: 0 });
  return nonAdjacent;
}

export function alignChunkWords(
  refNorms: string[],
  asrWords: WordTiming[],
  chunkStart: number,
  chunkEnd: number,
): { timings: Array<[number, number]>; matchedCount: number } {
  const nRef = refNorms.length;
  if (nRef === 0) return { timings: [], matchedCount: 0 };

  const asrNorms = asrWords.map((w) => w.norm);
  const blocks = getMatchingBlocks(refNorms, asrNorms);

  const matched: Array<[number, number] | null> = Array.from({ length: nRef }, () => null);
  let matchedCount = 0;
  for (const block of blocks) {
    for (let offset = 0; offset < block.size; offset++) {
      const rIdx = block.a + offset;
      const aIdx = block.b + offset;
      const aw = asrWords[aIdx];
      if (!aw) continue;
      const s = Math.max(chunkStart, Math.min(chunkEnd, chunkStart + aw.start));
      const e = Math.max(s, Math.min(chunkEnd, chunkStart + aw.end));
      matched[rIdx] = [s, e];
      matchedCount += 1;
    }
  }

  // Interpolate unmatched gaps linearly between nearest matched anchors
  const out: Array<[number, number]> = Array.from({ length: nRef }, () => [0, 0]);
  let i = 0;
  while (i < nRef) {
    const cur = matched[i];
    if (cur !== null && cur !== undefined) {
      out[i] = cur;
      i += 1;
      continue;
    }
    const gapStartIdx = i;
    while (i < nRef && matched[i] === null) {
      i += 1;
    }
    const gapEndIdx = i;
    const gapLen = gapEndIdx - gapStartIdx;

    const leftT = gapStartIdx > 0 ? (out[gapStartIdx - 1]?.[1] ?? chunkStart) : chunkStart;
    const rightAnchor = gapEndIdx < nRef ? matched[gapEndIdx] : null;
    const rawRightT = rightAnchor ? rightAnchor[0] : chunkEnd;
    const rightT = rawRightT < leftT ? leftT : rawRightT;
    const span = rightT - leftT;
    const step = gapLen > 0 ? span / gapLen : 0;

    for (let k = 0; k < gapLen; k++) {
      const ws = leftT + k * step;
      const we = step > 0 ? leftT + (k + 1) * step : ws + 0.04;
      out[gapStartIdx + k] = [ws, Math.min(chunkEnd, Math.max(ws, we))];
    }
  }

  let prevStart = chunkStart;
  for (let idx = 0; idx < nRef; idx++) {
    const pair = out[idx] ?? [prevStart, prevStart];
    let s = pair[0];
    let e = pair[1];
    if (s < prevStart) s = prevStart;
    if (e <= s) e = Math.min(chunkEnd, s + 0.02);
    out[idx] = [round3(s), round3(e)];
    prevStart = s;
  }

  return { timings: out, matchedCount };
}

export async function transcribeSegment(params: {
  client: AlignGenAIClient;
  segLabel: string;
  wavPath: string;
  pacer: SlidingTPMPacer;
  maxRetries?: number;
  sleepFn?: SleepFn;
  ffmpegRunner?: FfmpegRunner;
}): Promise<WordTiming[]> {
  const {
    client,
    segLabel,
    wavPath,
    pacer,
    maxRetries = 6,
    sleepFn = defaultSleep,
    ffmpegRunner = defaultRunFfmpeg,
  } = params;

  const wav = readWavFile(wavPath);
  const segDur = wav.numFrames / wav.sampleRate;
  const estTokens = segDur * AUDIO_TOKENS_PER_SEC + 150.0;

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "align-seg-"));
  const mp3Path = path.join(tmpDir, `${segLabel}.mp3`);

  try {
    ffmpegRunner([
      "-y",
      "-v",
      "error",
      "-i",
      wavPath,
      "-c:a",
      "libmp3lame",
      "-b:a",
      "64k",
      "-ac",
      "1",
      mp3Path,
    ]);

    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      await pacer.acquire(estTokens);
      let uploaded: { uri?: string; mimeType?: string; name?: string } | null = null;
      try {
        uploaded = await client.files.upload({
          file: mp3Path,
          config: { mimeType: "audio/mp3" },
        });
        if (!uploaded.uri) {
          throw new Error(`${segLabel}: file upload returned no URI`);
        }
        const response = await client.interactions.create(
          {
            model: TRANSCRIBE_MODEL,
            input: [
              {
                type: "audio",
                uri: uploaded.uri,
                mime_type: uploaded.mimeType || "audio/mp3",
              },
            ],
            generation_config: {
              transcription_config: {
                language_codes: ["en-GB"],
                mode: {
                  type: "verbatim",
                  timestamp_granularities: ["word"],
                },
              },
            },
            store: false,
          },
          { timeout_ms: 120_000 },
        );
        const { words, rawCount } = extractWordAnnotations(response);
        if (words.length === 0) {
          throw new Error(
            `${segLabel}: 0 word_info annotations returned (output_text=${JSON.stringify(response.output_text ?? null)})`,
          );
        }
        const maxPlausible = Math.max(50, Math.trunc(segDur * 5.0));
        if (rawCount > maxPlausible) {
          throw new Error(
            `${segLabel}: probable ASR loop (${rawCount} raw words > ${maxPlausible} for ${segDur.toFixed(1)}s)`,
          );
        }
        return words;
      } catch (exc) {
        const errStr = exc instanceof Error ? exc.message : String(exc);
        const errLower = errStr.toLowerCase();
        if (errLower.includes("per day") || errLower.includes("free tier") || errLower.includes("daily")) {
          throw new Error(`${segLabel} hit daily quota limit: ${errStr}`, { cause: exc });
        }
        if (isPermanentApiError(exc)) {
          throw new Error(`${segLabel} permanent API error: ${errStr}`, { cause: exc });
        }
        if (attempt >= maxRetries) {
          throw new Error(`${segLabel} transcription failed after ${maxRetries + 1} tries: ${errStr}`, {
            cause: exc,
          });
        }
        const hintS = parseRetryAfter(errStr);
        const sleepS =
          hintS !== null
            ? Math.min(75.0, hintS + 2.0)
            : Math.min(60.0, 2 ** attempt + 0.5 + Math.random());
        console.error(
          `  [RETRY ${attempt + 1}/${maxRetries}] ${segLabel}: sleeping ${sleepS.toFixed(1)}s (${errStr})`,
        );
        await sleepFn(sleepS);
      } finally {
        if (uploaded?.name) {
          try {
            await client.files.delete({ name: uploaded.name });
          } catch {
            // Best-effort remote cleanup.
          }
        }
      }
    }
    return [];
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

export async function transcribeChunk(params: {
  client: AlignGenAIClient;
  chunkId: string;
  wavPath: string;
  cachePath: string;
  pacer: SlidingTPMPacer;
  maxRetries?: number;
  sleepFn?: SleepFn;
  ffmpegRunner?: FfmpegRunner;
}): Promise<WordTiming[]> {
  const { client, chunkId, wavPath, cachePath, pacer, maxRetries = 6, sleepFn, ffmpegRunner } = params;

  if (fs.existsSync(cachePath) && fs.statSync(cachePath).isFile()) {
    const cached: unknown = JSON.parse(fs.readFileSync(cachePath, "utf-8"));
    if (Array.isArray(cached) && cached.length > 0) {
      return cached as WordTiming[];
    }
  }

  fs.mkdirSync(path.dirname(cachePath), { recursive: true });
  const splitDir = fs.mkdtempSync(path.join(os.tmpdir(), "align-split-"));
  const words: WordTiming[] = [];

  try {
    const segments = splitWavAtSilence(wavPath, splitDir);
    for (let idx = 0; idx < segments.length; idx++) {
      const seg = segments[idx];
      if (!seg) continue;
      const label = segments.length === 1 ? chunkId : `${chunkId}_p${idx}`;
      const segWords = await transcribeSegment({
        client,
        segLabel: label,
        wavPath: seg.path,
        pacer,
        maxRetries,
        sleepFn,
        ffmpegRunner,
      });
      for (const w of segWords) {
        words.push({
          text: w.text,
          norm: w.norm,
          start: round3(w.start + seg.offsetSec),
          end: round3(w.end + seg.offsetSec),
        });
      }
    }
  } finally {
    fs.rmSync(splitDir, { recursive: true, force: true });
  }

  writeFileAtomic(cachePath, `${JSON.stringify(words, null, 2)}\n`);
  return words;
}

export function buildAlignedReaderJson(params: {
  chapterId: string;
  blocks: RawBlock[];
  chunks: ChunkSpec[];
  offsets: ChunkOffset[];
  asrByChunk: Record<string, WordTiming[]>;
  audioUrl: string;
}): { readerDoc: ReaderDoc; stats: AlignmentStats } {
  const { chapterId, blocks, chunks, offsets, asrByChunk, audioUrl } = params;
  const blockLookup = new Map<number, RawBlock>();
  for (const blk of blocks) {
    blockLookup.set(blk.index, blk);
  }

  const alignedBlocks = new Map<number, AlignedBlock>();
  let totalRef = 0;
  let totalMatched = 0;
  const perChunkStats: ChunkAlignmentStat[] = [];

  const pairCount = Math.min(chunks.length, offsets.length);
  for (let ci = 0; ci < pairCount; ci++) {
    const chunk = chunks[ci];
    const off = offsets[ci];
    if (!chunk || !off) continue;

    const cid = chunk.chunk_id;
    const asrWords = asrByChunk[cid];
    if (!asrWords) {
      throw new Error(`Missing ASR words for chunk ${cid}`);
    }
    const chunkBlocks = chunk.block_indices.map((idx) => {
      const found = blockLookup.get(idx);
      if (!found) {
        throw new Error(`Chunk ${cid} references unknown block index ${idx}`);
      }
      return found;
    });

    const refTokensFlat: Array<{ blockIdx: number; c0: number; c1: number; norm: string }> = [];
    const blockTokens = new Map<number, Array<[number, number, number]>>();
    for (const blk of chunkBlocks) {
      const toks = tokenizeBlockWords(blk.text);
      const entries: Array<[number, number, number]> = [];
      for (const tok of toks) {
        const tokPos = refTokensFlat.length;
        refTokensFlat.push({ blockIdx: blk.index, c0: tok.start, c1: tok.end, norm: tok.norm });
        entries.push([tokPos, tok.start, tok.end]);
      }
      blockTokens.set(blk.index, entries);
    }

    const refNorms = refTokensFlat.map((t) => t.norm);
    const { timings: wordTimes, matchedCount } = alignChunkWords(
      refNorms,
      asrWords,
      off.start,
      off.end,
    );
    const matchRate = refNorms.length > 0 ? matchedCount / refNorms.length : 1.0;
    totalRef += refNorms.length;
    totalMatched += matchedCount;
    perChunkStats.push({
      chunk_id: cid,
      ref_words: refNorms.length,
      asr_words: asrWords.length,
      matched: matchedCount,
      match_rate: round1(matchRate * 100),
    });
    if (matchRate < 0.5) {
      throw new Error(
        `${cid}: ASR alignment match rate too low (${(matchRate * 100).toFixed(1)}% < 50%)`,
      );
    }

    for (const blk of chunkBlocks) {
      const bIdx = blk.index;
      const bText = blk.text;
      const tokEntries = blockTokens.get(bIdx) ?? [];
      const wEntries: Array<[number, number, number, number]> = tokEntries.map(([tokPos, c0, c1]) => {
        const timing = wordTimes[tokPos] ?? [round3(off.start), round3(off.end)];
        return [timing[0], timing[1], c0, c1];
      });

      const sSpans = splitSentences(bText, blk.tag);
      const sEntries: Array<[number, number, number, number]> = sSpans.map(([sC0, sC1]) => {
        const inSent = wEntries.filter((w) => w[2] >= sC0 && w[3] <= sC1);
        const firstSent = inSent[0];
        const lastSent = inSent[inSent.length - 1];
        if (firstSent && lastSent) {
          return [firstSent[0], lastSent[1], sC0, sC1];
        }
        const firstWord = wEntries[0];
        const lastWord = wEntries[wEntries.length - 1];
        if (firstWord && lastWord) {
          return [firstWord[0], lastWord[1], sC0, sC1];
        }
        return [round3(off.start), round3(off.end), sC0, sC1];
      });

      const firstW = wEntries[0];
      const lastW = wEntries[wEntries.length - 1];
      alignedBlocks.set(bIdx, {
        index: bIdx,
        chapterIndex: blk.chapter_index,
        tag: blk.tag,
        text: bText,
        start: firstW ? firstW[0] : round3(off.start),
        end: lastW ? lastW[1] : round3(off.end),
        sentences: sEntries,
        words: wEntries,
      });
    }
  }

  if (alignedBlocks.size !== blocks.length) {
    throw new Error(`Aligned ${alignedBlocks.size} blocks, expected ${blocks.length}`);
  }

  const orderedBlocks: AlignedBlock[] = [];
  for (let i = 0; i < blocks.length; i++) {
    const blk = alignedBlocks.get(i);
    if (!blk) {
      throw new Error(`Missing aligned block at index ${i}`);
    }
    orderedBlocks.push(blk);
  }

  const lastOffset = offsets[offsets.length - 1];
  const totalDuration = round3(lastOffset ? lastOffset.end : 0);

  const uniqueChapters = new Set(blocks.map((b) => b.chapter_index));
  const numChapters = uniqueChapters.size;
  const ch1Title = blocks.find((b) => b.chapter_index === 1)?.chapter_title ?? "";

  const chaptersMap = new Map<number, AlignedChapter>();
  for (let i = 0; i < blocks.length; i++) {
    const blkRaw = blocks[i];
    const blkAl = orderedBlocks[i];
    if (!blkRaw || !blkAl) continue;
    const chIdx = blkRaw.chapter_index;
    const existing = chaptersMap.get(chIdx);
    if (!existing) {
      let title: string;
      if (chIdx === 0) {
        if (numChapters === 1) {
          title = blkRaw.chapter_title;
        } else if (ch1Title.toLowerCase() === "introduction") {
          title = "Overview";
        } else {
          title = "Introduction";
        }
      } else {
        title = `${chIdx}. ${blkRaw.chapter_title}`;
      }
      chaptersMap.set(chIdx, {
        index: chIdx,
        title,
        start: blkAl.start,
        end: blkAl.end,
        blockIndex: blkAl.index,
      });
    } else {
      existing.end = blkAl.end;
    }
  }

  const chaptersList = [...chaptersMap.keys()]
    .sort((a, b) => a - b)
    .map((k) => chaptersMap.get(k))
    .filter((c): c is AlignedChapter => c !== undefined);

  const firstChapter = chaptersList[0];
  if (firstChapter) {
    firstChapter.start = 0.0;
    for (let i = 0; i < chaptersList.length - 1; i++) {
      const cur = chaptersList[i];
      const next = chaptersList[i + 1];
      if (cur && next) {
        cur.end = next.start;
      }
    }
    const lastChapter = chaptersList[chaptersList.length - 1];
    if (lastChapter) {
      lastChapter.end = totalDuration;
    }
  }

  const overallRate = totalRef > 0 ? totalMatched / totalRef : 1.0;
  if (overallRate < 0.7) {
    throw new Error(`Overall alignment match rate ${(overallRate * 100).toFixed(1)}% < 70%`);
  }

  const readerDoc: ReaderDoc = {
    id: chapterId,
    title: blocks[0]?.text ?? "",
    audioUrl,
    duration: totalDuration,
    chapters: chaptersList,
    blocks: orderedBlocks,
  };
  const stats: AlignmentStats = {
    total_ref_words: totalRef,
    total_matched: totalMatched,
    overall_match_pct: round1(overallRate * 100),
    duration: totalDuration,
    per_chunk: perChunkStats,
  };
  return { readerDoc, stats };
}

export function updateChaptersRegistry(params: {
  registryPath: string;
  chapterId: string;
  title: string;
  dataUrl: string;
  audioUrl: string;
  m4bUrl?: string;
  m4bFilename?: string;
}): void {
  const { registryPath, chapterId, title, dataUrl, audioUrl, m4bUrl, m4bFilename } = params;
  let entries: ChapterRegistryEntry[] = [];
  if (fs.existsSync(registryPath) && fs.statSync(registryPath).isFile()) {
    entries = JSON.parse(fs.readFileSync(registryPath, "utf-8")) as ChapterRegistryEntry[];
  }
  const entry: ChapterRegistryEntry = {
    id: chapterId,
    title,
    dataUrl,
    audioUrl,
  };
  if (m4bUrl) entry.m4bUrl = m4bUrl;
  if (m4bFilename) entry.m4bFilename = m4bFilename;

  entries = entries.filter((e) => e.id !== chapterId);
  entries.push(entry);
  entries.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  writeFileAtomic(registryPath, `${JSON.stringify(entries, null, 2)}\n`);
}

function parseIntFlag(raw: string, flagName: string, minValue: number): number {
  if (!/^-?\d+$/.test(raw)) {
    throw new Error(`Invalid integer for ${flagName}: ${raw}`);
  }
  const parsed = Number.parseInt(raw, 10);
  if (parsed < minValue) {
    throw new Error(`${flagName} must be >= ${minValue}, got ${parsed}`);
  }
  return parsed;
}

export function parseCliArgs(argv: string[] = process.argv.slice(2)): AlignCliOptions {
  const { values } = nodeParseArgs({
    args: argv,
    strict: true,
    allowPositionals: false,
    options: {
      "chapter-id": { type: "string", default: "chapter1" },
      "blocks-json": { type: "string", default: DEFAULT_BLOCKS_JSON },
      "chunks-json": { type: "string", default: DEFAULT_CHUNKS_JSON },
      "wav-cache-dir": { type: "string", default: DEFAULT_WAV_CACHE },
      "audio-file": { type: "string", default: DEFAULT_AUDIO_FILE },
      "m4b-filename": { type: "string", default: "" },
      "out-json": { type: "string", default: path.join(PUBLIC_DATA_DIR, "chapter1.json") },
      workers: { type: "string", default: "1" },
      "max-chunks": { type: "string", default: "0" },
      help: { type: "boolean", short: "h", default: false },
    },
  });

  return {
    chapterId: values["chapter-id"],
    blocksJson: values["blocks-json"],
    chunksJson: values["chunks-json"],
    wavCacheDir: values["wav-cache-dir"],
    audioFile: values["audio-file"],
    m4bFilename: values["m4b-filename"],
    outJson: values["out-json"],
    workers: parseIntFlag(values.workers, "--workers", 1),
    maxChunks: parseIntFlag(values["max-chunks"], "--max-chunks", 0),
    help: values.help,
  };
}

export function formatHelp(): string {
  return [
    "usage: align_chapter.ts [options]",
    "",
    "Align audiobook chunks to verbatim blocks.",
    "",
    "options:",
    "  -h, --help                show this help message and exit",
    "  --chapter-id ID           chapter identifier (default: chapter1)",
    `  --blocks-json PATH        blocks JSON path (default: ${DEFAULT_BLOCKS_JSON})`,
    `  --chunks-json PATH        chunks JSON path (default: ${DEFAULT_CHUNKS_JSON})`,
    `  --wav-cache-dir PATH      chunk WAV cache directory (default: ${DEFAULT_WAV_CACHE})`,
    `  --audio-file PATH         deprecated local reference flag (default: ${DEFAULT_AUDIO_FILE})`,
    "  --m4b-filename NAME       optional download filename for chapter .m4b",
    `  --out-json PATH           output reader JSON path (default: ${path.join(PUBLIC_DATA_DIR, "chapter1.json")})`,
    "  --workers N               concurrent transcription workers (default: 1)",
    "  --max-chunks N            if >0, test only first N chunks and exit (default: 0)",
  ].join("\n");
}

export async function main(argv: string[] = process.argv.slice(2)): Promise<void> {
  const args = parseCliArgs(argv);
  if (args.help) {
    console.log(formatHelp());
    return;
  }

  const blocks = JSON.parse(fs.readFileSync(args.blocksJson, "utf-8")) as RawBlock[];
  const chunks = JSON.parse(fs.readFileSync(args.chunksJson, "utf-8")) as ChunkSpec[];
  const offsets = computeChunkOffsets(chunks, args.wavCacheDir);
  const apiKey = resolveApiKey();
  const client = createGenAIClient(apiKey);
  const alignCacheDir = path.join(ALIGN_CACHE_ROOT, args.chapterId);
  const pacer = new SlidingTPMPacer();

  const allPairs = chunks.map((ch, idx) => ({ ch, off: offsets[idx] })).filter(
    (pair): pair is { ch: ChunkSpec; off: ChunkOffset } => pair.off !== undefined,
  );
  const targetPairs = args.maxChunks > 0 ? allPairs.slice(0, args.maxChunks) : allPairs;

  const asrByChunk: Record<string, WordTiming[]> = {};
  let nextIdx = 0;
  const workerCount = Math.max(1, Math.min(args.workers, targetPairs.length));

  async function workerLoop(): Promise<void> {
    while (true) {
      const idx = nextIdx;
      nextIdx += 1;
      const pair = targetPairs[idx];
      if (!pair) return;
      const words = await transcribeChunk({
        client,
        chunkId: pair.ch.chunk_id,
        wavPath: pair.off.wav_path,
        cachePath: path.join(alignCacheDir, `${pair.ch.chunk_id}.json`),
        pacer,
      });
      asrByChunk[pair.ch.chunk_id] = words;
      console.log(`ASR OK ${pair.ch.chunk_id}: ${words.length} words`);
    }
  }

  await Promise.all(Array.from({ length: workerCount }, () => workerLoop()));

  if (args.maxChunks > 0) {
    const first = targetPairs[0];
    if (!first) return;
    const blockLookup = new Map(blocks.map((b) => [b.index, b]));
    const refNorms: string[] = [];
    for (const idx of first.ch.block_indices) {
      const blk = blockLookup.get(idx);
      if (!blk) continue;
      for (const tok of tokenizeBlockWords(blk.text)) {
        refNorms.push(tok.norm);
      }
    }
    const asrWords = asrByChunk[first.ch.chunk_id] ?? [];
    const { matchedCount } = alignChunkWords(refNorms, asrWords, first.off.start, first.off.end);
    const pct = refNorms.length > 0 ? (matchedCount / refNorms.length) * 100 : 100;
    console.log(
      `PROBE ${first.ch.chunk_id}: ref=${refNorms.length} asr=${asrWords.length} matched=${matchedCount} (${pct.toFixed(1)}%)`,
    );
    return;
  }

  const audioUrl = `/audio/${args.chapterId}.mp3`;
  const dataUrl = `/data/${args.chapterId}.json`;
  const { readerDoc, stats } = buildAlignedReaderJson({
    chapterId: args.chapterId,
    blocks,
    chunks,
    offsets,
    asrByChunk,
    audioUrl,
  });

  writeFileAtomic(args.outJson, `${JSON.stringify(readerDoc)}\n`);
  updateChaptersRegistry({
    registryPath: path.join(path.dirname(args.outJson), "chapters.json"),
    chapterId: args.chapterId,
    title: readerDoc.title,
    dataUrl,
    audioUrl,
    m4bUrl: `/audio/${args.chapterId}.m4b`,
    m4bFilename: args.m4bFilename || undefined,
  });

  console.log(
    `\nALIGNED ${args.chapterId}: blocks=${readerDoc.blocks.length} chapters=${readerDoc.chapters.length} duration=${stats.duration.toFixed(2)}s match=${stats.total_matched}/${stats.total_ref_words} (${stats.overall_match_pct}%)`,
  );
  for (const row of stats.per_chunk) {
    console.log(
      `  ${row.chunk_id}: ${row.matched}/${row.ref_words} (${row.match_rate}%) [asr=${row.asr_words}]`,
    );
  }
}

if (import.meta.main) {
  await main();
}
