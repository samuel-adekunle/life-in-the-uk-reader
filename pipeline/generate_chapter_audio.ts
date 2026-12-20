#!/usr/bin/env bun
/** Section-aligned Gemini 3.8 TTS pipeline (supports Flex 50% discount) and audiobook builder. */

import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { parseArgs as nodeParseArgs } from "node:util";
import { GoogleGenAI } from "@google/genai";

export const REPO_ROOT = path.resolve(import.meta.dir, "..");
export const WORK_ROOT = path.join(REPO_ROOT, "work");
export const DEFAULT_OUTPUT_DIR = path.join(REPO_ROOT, "audio_out");
export const KEY_FILE = path.join(os.homedir(), ".config", "gemini", "api-key");

export const DEFAULT_MODEL = "gemini-3.8-flash-tts";
export const SAMPLE_RATE = 24000;
export const CHANNELS = 1;
export const SAMPLE_WIDTH = 2;

export const TARGET_MIN_WORDS = 450;
export const TARGET_MAX_WORDS = 600;
export const HARD_MAX_WORDS = 700;
export const ASSUMED_WPM = 150.0;
export const CHAPTER_PAUSE_MS = 1200;
export const SUBCHUNK_PAUSE_MS = 450;

export const AUDIO_TOKENS_PER_SEC = 25.0;
export const MODEL_PRICING_PER_1M: Record<string, { input: number; output_audio: number }> = {
  "gemini-3.8-flash-tts:standard": { input: 0.5, output_audio: 9.0 },
  "gemini-3.8-flash-tts:flex": { input: 0.25, output_audio: 4.5 },
  "gemini-3.8-flash-lite-tts:standard": { input: 0.5, output_audio: 6.0 },
  "gemini-3.8-flash-lite-tts:flex": { input: 0.25, output_audio: 3.0 },
};

export const SOURCE_TYPO_REPLACEMENTS: ReadonlyArray<readonly [string, string]> = [
  ["Antigua y Barbuda", "Antigua and Barbuda"],
  ["Trinidad y Tobago", "Trinidad and Tobago"],
  ["Send her victorious,", "Send him victorious,"],
];

const INLINE_TAG_RE = /<(?:short|long)\s+pause>/gi;
const RETRY_IN_RE = /retry in (?:(\d+)m)?([0-9.]+)s/i;
const YEAR_ROW_RE = /^(\d{4})\s+(.+)$/;
const TRAILING_CONJ_RE = /\b(?:or|and)$/i;

export type ServiceTier = "flex" | "standard";

export interface SourceBlock {
  index: number;
  chapter_index: number;
  chapter_title: string;
  tag: string;
  text: string;
  words: number;
}

export interface TtsChunk {
  chunk_id: string;
  chunk_index: number;
  chapter_index: number;
  chapter_title: string;
  is_chapter_start: boolean;
  block_start: number;
  block_end: number;
  block_indices: number[];
  raw_words: number;
  spoken_words: number;
  est_duration_sec: number;
  est_audio_tokens: number;
  text: string;
}

export interface WavData {
  channels: number;
  sampleWidth: number;
  sampleRate: number;
  numFrames: number;
  pcmData: Uint8Array;
}

export interface WavStats {
  frames: number;
  duration_sec: number;
  wpm: number;
  wpm_flagged?: boolean;
}

export interface CostSummary {
  model: string;
  serviceTier: ServiceTier;
  numChunks: number;
  numChapters: number;
  totalSpoken: number;
  minSpoken: number;
  maxSpoken: number;
  totalEstSec: number;
  totalEstMin: number;
  estInTokens: number;
  estOutTokens: number;
  estCostUsd: number;
}

export interface TtsTextContentItem {
  type: "text";
  text: string;
  annotations?: Array<{ type: "speech_metadata"; style: string }>;
}

export interface TtsInteractionRequest {
  model: string;
  input: Array<{ type: "user_input"; content: TtsTextContentItem[] }>;
  response_format: { type: "audio"; mime_type: "audio/wav"; sample_rate: number };
  generation_config: { speech_config: Array<{ voice: string }> };
  store: boolean;
  service_tier?: ServiceTier;
}

export interface TtsInteractionResponse {
  output_audio?: {
    data?: string | Uint8Array | null;
    mime_type?: string;
  } | null;
}

export interface TtsGenAIClient {
  interactions: {
    create(
      params: TtsInteractionRequest,
      options?: { timeout_ms?: number; retries?: { strategy: "none" } },
    ): Promise<TtsInteractionResponse>;
  };
}

export interface TtsCliOptions {
  chapterId: string;
  blocksJson: string;
  chunksJson: string;
  cacheRoot: string;
  outputBasename: string;
  outputDir: string;
  dryRun: boolean;
  model: string;
  voice: string;
  style: string;
  serviceTier: ServiceTier;
  fixSourceTypos: boolean;
  delay: number;
  timeout: number;
  maxRetries: number;
  wpmMin: number;
  wpmMax: number;
  wpmRetries: number;
  strictWpm: boolean;
  force: boolean;
  help: boolean;
}

export type SleepFn = (seconds: number) => Promise<void>;
export type CommandRunner = (cmd: string, args: string[]) => string;

function round1(value: number): number {
  return Math.round(value * 10) / 10;
}

/** Match Python round() half-to-even semantics for chunk balancing parity. */
function roundHalfToEven(value: number): number {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

function defaultSleep(seconds: number): Promise<void> {
  return Bun.sleep(Math.max(0, Math.round(seconds * 1000)));
}

function defaultRunCommand(cmd: string, args: string[]): string {
  const proc = Bun.spawnSync([cmd, ...args], {
    stdout: "pipe",
    stderr: "pipe",
  });
  if (proc.exitCode !== 0) {
    const stderr = proc.stderr.toString().trim();
    throw new Error(`${cmd} failed (exit ${proc.exitCode}): ${stderr}`);
  }
  return proc.stdout.toString();
}

export function resolveApiKey(
  env: NodeJS.ProcessEnv = process.env,
  keyFile: string = KEY_FILE,
): string | null {
  const envKey = env.GEMINI_API_KEY?.trim() ?? "";
  if (envKey) return envKey;
  if (fs.existsSync(keyFile) && fs.statSync(keyFile).isFile()) {
    const fileKey = fs.readFileSync(keyFile, "utf-8").trim();
    if (fileKey) return fileKey;
  }
  return null;
}

export function createGenAIClient(apiKey: string, timeoutSec: number = 600.0): TtsGenAIClient {
  const sdk = new GoogleGenAI({
    apiKey,
    httpOptions: {
      apiVersion: "v1beta",
      timeout: Math.trunc(timeoutSec * 1000),
      retryOptions: { attempts: 1 },
    },
  });
  return {
    interactions: {
      create: (params, options) =>
        sdk.interactions.create(params, { ...options, retries: { strategy: "none" } }),
    },
  };
}

export function applySpeechFixes(text: string, fixTypos: boolean): string {
  if (!fixTypos) return text;
  let out = text;
  for (const [wrong, right] of SOURCE_TYPO_REPLACEMENTS) {
    out = out.replaceAll(wrong, right);
  }
  return out;
}

export function countSpokenWords(speechText: string): number {
  const cleaned = speechText.replace(INLINE_TAG_RE, " ").trim();
  if (!cleaned) return 0;
  let count = 0;
  for (const tok of cleaned.split(/\s+/)) {
    if (tok !== "•") count += 1;
  }
  return count;
}

export function formatHeadingForSpeech(text: string, tag: string): string {
  const pause = tag === "h1" || tag === "h2" ? "<long pause>" : "<short pause>";
  if (text.endsWith(".") || text.endsWith("!") || text.endsWith("?") || text.endsWith(":")) {
    return `${text} ${pause}`;
  }
  return `${text}. ${pause}`;
}

export function formatUnitBlocks(unitBlocks: SourceBlock[], fixTypos: boolean): string {
  const first = unitBlocks[0];
  if (!first) return "";

  if (first.tag === "h4" && first.text === "Commonwealth members") {
    const heading = formatHeadingForSpeech(first.text, "h4");
    const countries = unitBlocks.slice(1).map((b) => applySpeechFixes(b.text, fixTypos));
    const groups: string[] = [];
    for (let i = 0; i < countries.length; i += 10) {
      groups.push(`${countries.slice(i, i + 10).join(", ")}.`);
    }
    return `${heading}\n${groups.join(" <short pause> ")}`;
  }

  if (first.text === "Population growth in the UK") {
    const formattedRows: string[] = [`${first.text}. <short pause>`];
    for (const b of unitBlocks.slice(1)) {
      const rowTxt = applySpeechFixes(b.text, fixTypos);
      if (rowTxt === "Year Population") continue;
      const m = YEAR_ROW_RE.exec(rowTxt);
      if (m) {
        formattedRows.push(`${m[1]}: ${m[2]}. <short pause>`);
      } else if (rowTxt.startsWith("Source:")) {
        formattedRows.push(`${rowTxt}.`);
      } else {
        formattedRows.push(rowTxt);
      }
    }
    return formattedRows.join("\n");
  }

  if (first.text.startsWith("‘") && unitBlocks.length > 1) {
    const poemLines: string[] = [];
    let attrLine = "";
    for (const b of unitBlocks) {
      const t = applySpeechFixes(b.text, fixTypos);
      if (t.startsWith("(") && t.endsWith(")")) {
        attrLine = t;
      } else {
        poemLines.push(t);
      }
    }
    let stanza = poemLines.join("\n");
    if (!/[.!?';:’"”]$/.test(stanza)) {
      stanza = `${stanza}.`;
    }
    if (attrLine) {
      return `${stanza}\n<short pause> ${attrLine}. <short pause>`;
    }
    return `${stanza} <short pause>`;
  }

  const parts: string[] = [];
  let i = 0;
  while (i < unitBlocks.length) {
    const blk = unitBlocks[i];
    if (!blk) break;
    const tag = blk.tag;
    const txt = applySpeechFixes(blk.text, fixTypos);

    if (tag === "h1" || tag === "h2" || tag === "h3" || tag === "h4") {
      parts.push(formatHeadingForSpeech(txt, tag));
      i += 1;
      continue;
    }

    if (tag === "h6") {
      const cap = /[.!?;:]$/.test(txt) ? txt : `${txt}.`;
      parts.push(`${cap} <short pause>`);
      i += 1;
      continue;
    }

    if (txt.startsWith("• ")) {
      const bulletLines: string[] = [];
      while (i < unitBlocks.length) {
        const cur = unitBlocks[i];
        if (!cur || !cur.text.startsWith("• ")) break;
        let item = applySpeechFixes(cur.text.slice(2).trim(), fixTypos);
        if (item && !/[.!?;:,]$/.test(item) && !TRAILING_CONJ_RE.test(item)) {
          item += ".";
        }
        bulletLines.push(item);
        i += 1;
      }
      parts.push(bulletLines.join(" <short pause> "));
      continue;
    }

    parts.push(txt);
    i += 1;
  }

  return parts.join("\n\n");
}

function sumBlockWords(blocks: SourceBlock[]): number {
  let total = 0;
  for (const b of blocks) total += b.words;
  return total;
}

export function groupChapterIntoUnits(chapterBlocks: SourceBlock[]): SourceBlock[][] {
  const units: SourceBlock[][] = [];
  let i = 0;
  const n = chapterBlocks.length;

  while (i < n) {
    const blk = chapterBlocks[i];
    if (!blk) break;

    if (blk.tag === "h4" && blk.text === "Commonwealth members") {
      let j = i + 1;
      while (j < n && !(chapterBlocks[j]?.tag.startsWith("h") ?? true)) {
        j += 1;
      }
      units.push(chapterBlocks.slice(i, j));
      i = j;
      continue;
    }

    if (blk.text === "Population growth in the UK") {
      let j = i + 1;
      while (j < n && !(chapterBlocks[j]?.tag.startsWith("h") ?? true)) {
        j += 1;
        if (chapterBlocks[j - 1]?.text.startsWith("Source:")) break;
      }
      units.push(chapterBlocks.slice(i, j));
      i = j;
      continue;
    }

    if (blk.text.startsWith("‘") && !blk.text.includes("’")) {
      const group: SourceBlock[] = [];
      while (i < n && group.length < 12) {
        const cur = chapterBlocks[i];
        if (!cur) break;
        if (
          group.length > 0 &&
          (cur.tag === "h1" || cur.tag === "h2" || cur.tag === "h3" || cur.tag === "h4" || cur.tag === "h6")
        ) {
          break;
        }
        group.push(cur);
        const ended = cur.text.includes("’");
        i += 1;
        if (ended) {
          const attr = chapterBlocks[i];
          if (attr && attr.text.startsWith("(") && attr.text.endsWith(")")) {
            group.push(attr);
            i += 1;
          }
          break;
        }
      }
      units.push(group);
      continue;
    }

    if (blk.tag === "h1" || blk.tag === "h2" || blk.tag === "h3" || blk.tag === "h4") {
      const group: SourceBlock[] = [blk];
      i += 1;
      while (i < n) {
        const h = chapterBlocks[i];
        if (!h || (h.tag !== "h1" && h.tag !== "h2" && h.tag !== "h3" && h.tag !== "h4")) break;
        group.push(h);
        i += 1;
      }
      const nxt = chapterBlocks[i];
      if (nxt) {
        if (nxt.text.startsWith("• ")) {
          while (i < n) {
            const b = chapterBlocks[i];
            if (!b || !b.text.startsWith("• ") || sumBlockWords(group) + b.words > 350) break;
            group.push(b);
            i += 1;
          }
        } else if (
          nxt.text !== "Population growth in the UK" &&
          !(nxt.text.startsWith("‘") && !nxt.text.includes("’"))
        ) {
          group.push(nxt);
          i += 1;
          if (nxt.text.endsWith(":")) {
            while (i < n) {
              const b = chapterBlocks[i];
              if (!b || !b.text.startsWith("• ") || sumBlockWords(group) + b.words > 350) break;
              group.push(b);
              i += 1;
            }
          }
        }
      }
      units.push(group);
      continue;
    }

    if (blk.text.endsWith(":") && i + 1 < n && chapterBlocks[i + 1]?.text.startsWith("• ")) {
      const group: SourceBlock[] = [blk];
      let wAcc = blk.words;
      i += 1;
      while (i < n) {
        const b = chapterBlocks[i];
        if (!b || !b.text.startsWith("• ") || wAcc + b.words > 350) break;
        group.push(b);
        wAcc += b.words;
        i += 1;
      }
      units.push(group);
      continue;
    }

    if (blk.text.startsWith("• ")) {
      const group: SourceBlock[] = [];
      let wAcc = 0;
      while (i < n) {
        const b = chapterBlocks[i];
        if (!b || !b.text.startsWith("• ") || wAcc + b.words > 350) break;
        group.push(b);
        wAcc += b.words;
        i += 1;
      }
      units.push(group);
      continue;
    }

    units.push([blk]);
    i += 1;
  }

  return units;
}

export function splitUnitGroupIfOversized(units: SourceBlock[][], maxWords: number): SourceBlock[][] {
  const out: SourceBlock[][] = [];
  for (const unit of units) {
    const w = sumBlockWords(unit);
    if (w <= maxWords || unit.length === 1) {
      out.push(unit);
      continue;
    }
    let cur: SourceBlock[] = [];
    let curW = 0;
    for (const blk of unit) {
      if (cur.length > 0 && curW + blk.words > maxWords) {
        out.push(cur);
        cur = [blk];
        curW = blk.words;
      } else {
        cur.push(blk);
        curW += blk.words;
      }
    }
    if (cur.length > 0) out.push(cur);
  }
  return out;
}

function sumUnitGroupWords(group: SourceBlock[][]): number {
  let total = 0;
  for (const u of group) total += sumBlockWords(u);
  return total;
}

export function partitionUnitsBalanced(units: SourceBlock[][]): SourceBlock[][][] {
  const totalWords = sumUnitGroupWords(units);
  if (totalWords <= 625) return [units];

  let numChunks = Math.max(2, roundHalfToEven(totalWords / 520));
  if (totalWords / numChunks > TARGET_MAX_WORDS) {
    numChunks += 1;
  }
  const idealWords = totalWords / numChunks;

  const chunks: SourceBlock[][][] = [];
  let cur: SourceBlock[][] = [];
  let curWords = 0;
  let remainingWords = totalWords;

  for (const unit of units) {
    const uWords = sumBlockWords(unit);
    const firstTag = unit[0]?.tag ?? "";
    const startsH3 = firstTag === "h3";
    const startsH4 = firstTag === "h4";

    let shouldSplit = false;
    if (cur.length > 0) {
      if (curWords + uWords > HARD_MAX_WORDS) {
        shouldSplit = true;
      } else if (remainingWords >= TARGET_MIN_WORDS * 0.75) {
        if (curWords + uWords > TARGET_MAX_WORDS && curWords >= 320) {
          shouldSplit = true;
        } else if (startsH3 && curWords >= idealWords * 0.78) {
          shouldSplit = true;
        } else if (startsH4 && curWords >= idealWords * 0.88) {
          shouldSplit = true;
        } else if (curWords >= idealWords && curWords + uWords - idealWords > idealWords - curWords) {
          shouldSplit = true;
        }
      }
    }

    if (shouldSplit) {
      chunks.push(cur);
      cur = [unit];
      curWords = uWords;
    } else {
      cur.push(unit);
      curWords += uWords;
    }
    remainingWords -= uWords;
  }

  if (cur.length > 0) {
    const prevChunk = chunks[chunks.length - 1];
    if (prevChunk && curWords < 160) {
      let prevWords = sumUnitGroupWords(prevChunk);
      if (prevWords + curWords <= HARD_MAX_WORDS) {
        prevChunk.push(...cur);
      } else {
        while (prevChunk.length > 1 && curWords < 180) {
          const moved = prevChunk[prevChunk.length - 1];
          if (!moved) break;
          const movedW = sumBlockWords(moved);
          if (prevWords - movedW < 220 || curWords + movedW > HARD_MAX_WORDS) break;
          prevChunk.pop();
          cur.unshift(moved);
          prevWords -= movedW;
          curWords += movedW;
        }
        chunks.push(cur);
      }
    } else {
      chunks.push(cur);
    }
  }

  return chunks;
}

export function verifyChunkCoverage(chunks: TtsChunk[], expectedBlocks: number): void {
  const seen: number[] = [];
  for (const ch of chunks) {
    if (ch.spoken_words > HARD_MAX_WORDS) {
      throw new Error(`${ch.chunk_id} exceeds ${HARD_MAX_WORDS} spoken words (${ch.spoken_words})`);
    }
    seen.push(...ch.block_indices);
  }

  const mismatch =
    seen.length !== expectedBlocks || seen.some((val, idx) => val !== idx);
  if (mismatch) {
    const seenSet = new Set(seen);
    const missing: number[] = [];
    for (let i = 0; i < expectedBlocks; i++) {
      if (!seenSet.has(i)) missing.push(i);
    }
    const counts = new Map<number, number>();
    for (const x of seen) counts.set(x, (counts.get(x) ?? 0) + 1);
    const dups = [...counts.entries()].filter(([, c]) => c > 1).map(([x]) => x);
    throw new Error(
      `Chunk block coverage mismatch! total=${seen.length} expected=${expectedBlocks} missing=${JSON.stringify(missing.slice(0, 10))} dups=${JSON.stringify(dups.slice(0, 10))}`,
    );
  }
}

export function buildChunks(blocks: SourceBlock[], fixTypos: boolean): TtsChunk[] {
  const chapters = new Map<number, SourceBlock[]>();
  for (const blk of blocks) {
    let list = chapters.get(blk.chapter_index);
    if (!list) {
      list = [];
      chapters.set(blk.chapter_index, list);
    }
    list.push(blk);
  }

  const chunks: TtsChunk[] = [];
  let chunkNum = 0;

  for (const chIdx of [...chapters.keys()].sort((a, b) => a - b)) {
    const chBlocks = chapters.get(chIdx);
    if (!chBlocks || chBlocks.length === 0) continue;
    const chTitle = chBlocks[0]?.chapter_title ?? "";
    const units = splitUnitGroupIfOversized(groupChapterIntoUnits(chBlocks), HARD_MAX_WORDS);
    const grouped = partitionUnitsBalanced(units);

    for (let partIdx = 0; partIdx < grouped.length; partIdx++) {
      const unitGroup = grouped[partIdx];
      if (!unitGroup) continue;
      const flatBlocks = unitGroup.flat();
      const firstBlock = flatBlocks[0];
      const lastBlock = flatBlocks[flatBlocks.length - 1];
      if (!firstBlock || !lastBlock) continue;

      const speechText = unitGroup
        .map((u) => formatUnitBlocks(u, fixTypos))
        .filter((p) => p.length > 0)
        .join("\n\n");
      const spokenWords = countSpokenWords(speechText);
      const rawWords = sumBlockWords(flatBlocks);
      const estSec = (spokenWords / ASSUMED_WPM) * 60.0;

      chunks.push({
        chunk_id: `chunk_${String(chunkNum).padStart(3, "0")}`,
        chunk_index: chunkNum,
        chapter_index: chIdx,
        chapter_title: chTitle,
        is_chapter_start: partIdx === 0,
        block_start: firstBlock.index,
        block_end: lastBlock.index,
        block_indices: flatBlocks.map((b) => b.index),
        raw_words: rawWords,
        spoken_words: spokenWords,
        est_duration_sec: round1(estSec),
        est_audio_tokens: Math.round(estSec * AUDIO_TOKENS_PER_SEC),
        text: speechText,
      });
      chunkNum += 1;
    }
  }

  verifyChunkCoverage(chunks, blocks.length);
  return chunks;
}

export function slugify(value: string): string {
  return value.replace(/[^a-zA-Z0-9._-]+/g, "_").replace(/^_+|_+$/g, "") || "default";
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

/** Escape non-ASCII code units as \uxxxx to match Python json.dumps(..., sort_keys=True). */
function pyJsonString(value: string): string {
  return JSON.stringify(value).replace(/[\u0080-\uffff]/g, (ch) => {
    return `\\u${ch.charCodeAt(0).toString(16).padStart(4, "0")}`;
  });
}

export function computeChunkHash(
  model: string,
  voiceId: string,
  style: string,
  text: string,
): string {
  const payload = `{"model": ${pyJsonString(model)}, "style": ${pyJsonString(style)}, "text": ${pyJsonString(text)}, "voice": ${pyJsonString(voiceId)}}`;
  return crypto.createHash("sha256").update(payload, "utf-8").digest("hex").slice(0, 16);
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

  return {
    channels,
    sampleWidth,
    sampleRate,
    numFrames: Math.floor(pcmData.byteLength / (channels * sampleWidth)),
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

  out.set([0x52, 0x49, 0x46, 0x46], 0);
  view.setUint32(4, 36 + dataSize, true);
  out.set([0x57, 0x41, 0x56, 0x45], 8);
  out.set([0x66, 0x6d, 0x74, 0x20], 12);
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, sampleWidth * 8, true);
  out.set([0x64, 0x61, 0x74, 0x61], 36);
  view.setUint32(40, dataSize, true);
  out.set(pcmData, 44);
  return out;
}

export function inspectWav(wavPath: string, spokenWords: number): WavStats {
  const wav = parseWav(fs.readFileSync(wavPath));
  if (wav.channels !== CHANNELS || wav.sampleWidth !== SAMPLE_WIDTH || wav.sampleRate !== SAMPLE_RATE) {
    throw new Error(
      `${path.basename(wavPath)}: unexpected WAV params (ch=${wav.channels}, sw=${wav.sampleWidth}, sr=${wav.sampleRate})`,
    );
  }
  if (wav.numFrames <= 0) {
    throw new Error(`${path.basename(wavPath)}: empty WAV (0 frames)`);
  }
  const durationSec = wav.numFrames / wav.sampleRate;
  const wpm = spokenWords / (durationSec / 60.0);
  return { frames: wav.numFrames, duration_sec: durationSec, wpm };
}

function hasRiffHeader(bytes: Uint8Array): boolean {
  return (
    bytes.byteLength >= 4 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46
  );
}

export async function synthesizeChunkWithRetries(params: {
  client: TtsGenAIClient;
  model: string;
  voiceId: string;
  style: string;
  serviceTier: ServiceTier;
  chunk: TtsChunk;
  outWav: string;
  maxRetries: number;
  wpmMin: number;
  wpmMax: number;
  wpmRetries: number;
  strictWpm: boolean;
  timeoutSec?: number;
  sleepFn?: SleepFn;
}): Promise<WavStats> {
  const {
    client,
    model,
    voiceId,
    style,
    serviceTier,
    chunk,
    outWav,
    maxRetries,
    wpmMin,
    wpmMax,
    wpmRetries,
    strictWpm,
    timeoutSec = 600.0,
    sleepFn = defaultSleep,
  } = params;

  const textItem: TtsTextContentItem = { type: "text", text: chunk.text };
  if (style.trim()) {
    textItem.annotations = [{ type: "speech_metadata", style: style.trim() }];
  }

  let wpmAttempt = 0;
  const tmpWav = `${outWav}.${process.pid}.${crypto.randomUUID()}.tmp`;

  try {
    while (true) {
      let stats: WavStats | null = null;
      for (let attempt = 0; attempt <= maxRetries; attempt++) {
        try {
          const request: TtsInteractionRequest = {
            model,
            input: [{ type: "user_input", content: [textItem] }],
            response_format: {
              type: "audio",
              mime_type: "audio/wav",
              sample_rate: SAMPLE_RATE,
            },
            generation_config: { speech_config: [{ voice: voiceId }] },
            store: false,
          };
          if (serviceTier !== "standard") {
            request.service_tier = serviceTier;
          }
          const interaction = await client.interactions.create(request, {
            timeout_ms: Math.trunc(timeoutSec * 1000),
          });
          const rawData = interaction.output_audio?.data;
          if (!rawData) {
            throw new Error("Empty output_audio returned by Gemini TTS");
          }
          const wavBytes =
            typeof rawData === "string"
              ? new Uint8Array(Buffer.from(rawData, "base64"))
              : rawData;
          if (!hasRiffHeader(wavBytes)) {
            throw new Error("Decoded audio payload is missing RIFF WAV header");
          }
          fs.mkdirSync(path.dirname(outWav), { recursive: true });
          fs.writeFileSync(tmpWav, wavBytes);
          stats = inspectWav(tmpWav, chunk.spoken_words);
          break;
        } catch (exc) {
          fs.rmSync(tmpWav, { force: true });
          const errStr = exc instanceof Error ? exc.message : String(exc);
          const errLower = errStr.toLowerCase();
          if (errLower.includes("per day") || errLower.includes("free tier") || errLower.includes("daily")) {
            throw new Error(`${chunk.chunk_id} hit daily quota limit: ${errStr}`, { cause: exc });
          }
          if (isPermanentApiError(exc)) {
            throw new Error(`${chunk.chunk_id} permanent API error: ${errStr}`, { cause: exc });
          }
          if (attempt >= maxRetries) {
            throw new Error(`${chunk.chunk_id} failed after ${maxRetries + 1} attempts: ${errStr}`, {
              cause: exc,
            });
          }
          const hintS = parseRetryAfter(errStr);
          const sleepS =
            hintS !== null
              ? Math.min(75.0, hintS + 2.0)
              : Math.min(60.0, 2 ** attempt + 0.3 + Math.random() * 0.9);
          console.error(
            `  [RETRY ${attempt + 1}/${maxRetries}] ${chunk.chunk_id}: ${errStr}; sleeping ${sleepS.toFixed(1)}s`,
          );
          await sleepFn(sleepS);
        }
      }

      if (!stats) {
        throw new Error(`${chunk.chunk_id} failed to produce valid audio stats`);
      }

      const wpm = stats.wpm;

      if (wpm >= wpmMin && wpm <= wpmMax) {
        fs.renameSync(tmpWav, outWav);
        return stats;
      }

      const msg = `${chunk.chunk_id} WPM=${wpm.toFixed(1)} outside [${wpmMin}, ${wpmMax}] (words=${chunk.spoken_words}, dur=${stats.duration_sec.toFixed(1)}s)`;
      if (wpmAttempt < wpmRetries) {
        wpmAttempt += 1;
        console.error(`  [WARN] ${msg}; regenerating (${wpmAttempt}/${wpmRetries})...`);
        fs.rmSync(tmpWav, { force: true });
        await sleepFn(1.5);
        continue;
      }

      if (strictWpm) {
        fs.rmSync(tmpWav, { force: true });
        throw new Error(`${msg} after ${wpmRetries} WPM retries`);
      }

      console.error(`  [WARN] Keeping flagged audio: ${msg}`);
      fs.renameSync(tmpWav, outWav);
      return { ...stats, wpm_flagged: true };
    }
  } finally {
    fs.rmSync(tmpWav, { force: true });
  }
}

export function escapeFfmeta(value: string): string {
  let out = value;
  for (const ch of ["\\", "=", ";", "#", "\n"]) {
    out = out.replaceAll(ch, `\\${ch}`);
  }
  return out;
}

export function stitchMasterWav(
  chunks: TtsChunk[],
  chunkWavs: string[],
): {
  masterWavBytes: Uint8Array;
  chaptersMeta: Array<{ title: string; startMs: number; endMs: number }>;
  totalMs: number;
  expectedChapters: number;
} {
  const chapterSilenceLen = Math.trunc((SAMPLE_RATE * CHAPTER_PAUSE_MS) / 1000) * SAMPLE_WIDTH;
  const subchunkSilenceLen = Math.trunc((SAMPLE_RATE * SUBCHUNK_PAUSE_MS) / 1000) * SAMPLE_WIDTH;
  const chapterSilence = new Uint8Array(chapterSilenceLen);
  const subchunkSilence = new Uint8Array(subchunkSilenceLen);

  const expectedChapters = new Set(chunks.map((c) => c.chapter_index)).size;
  const ch1Title = chunks.find((c) => c.chapter_index === 1)?.chapter_title ?? "";
  const chaptersMeta: Array<{ title: string; startMs: number; endMs: number }> = [];
  const pcmParts: Uint8Array[] = [];

  let curMs = 0;
  let curChapterIdx: number | null = null;
  let curChapterTitle = "";
  let curChapterStartMs = 0;

  const count = Math.min(chunks.length, chunkWavs.length);
  for (let i = 0; i < count; i++) {
    const chunk = chunks[i];
    const wavPath = chunkWavs[i];
    if (!chunk || !wavPath) continue;

    if (i > 0) {
      pcmParts.push(chunk.is_chapter_start ? chapterSilence : subchunkSilence);
      curMs += chunk.is_chapter_start ? CHAPTER_PAUSE_MS : SUBCHUNK_PAUSE_MS;
    }

    if (chunk.is_chapter_start) {
      if (curChapterIdx !== null) {
        chaptersMeta.push({
          title: curChapterTitle,
          startMs: curChapterStartMs,
          endMs: curMs - (i > 0 ? CHAPTER_PAUSE_MS : 0),
        });
      }
      curChapterIdx = chunk.chapter_index;
      if (curChapterIdx === 0) {
        if (expectedChapters === 1) {
          curChapterTitle = chunk.chapter_title;
        } else if (ch1Title.toLowerCase() === "introduction") {
          curChapterTitle = "Overview";
        } else {
          curChapterTitle = "Introduction";
        }
      } else {
        curChapterTitle = `${curChapterIdx}. ${chunk.chapter_title}`;
      }
      curChapterStartMs = curMs;
    }

    const wav = parseWav(fs.readFileSync(wavPath));
    if (wav.channels !== CHANNELS || wav.sampleWidth !== SAMPLE_WIDTH || wav.sampleRate !== SAMPLE_RATE) {
      throw new Error(
        `${path.basename(wavPath)}: unexpected WAV params (ch=${wav.channels}, sw=${wav.sampleWidth}, sr=${wav.sampleRate})`,
      );
    }
    pcmParts.push(wav.pcmData);
    curMs += Math.round((wav.numFrames * 1000.0) / SAMPLE_RATE);
  }

  if (curChapterIdx !== null) {
    chaptersMeta.push({
      title: curChapterTitle,
      startMs: curChapterStartMs,
      endMs: curMs,
    });
  }

  if (chaptersMeta.length !== expectedChapters) {
    throw new Error(
      `Expected ${expectedChapters} chapter metadata entries, got ${chaptersMeta.length}`,
    );
  }

  let totalBytes = 0;
  for (const part of pcmParts) totalBytes += part.byteLength;
  const combinedPcm = new Uint8Array(totalBytes);
  let offset = 0;
  for (const part of pcmParts) {
    combinedPcm.set(part, offset);
    offset += part.byteLength;
  }

  return {
    masterWavBytes: encodeWav({
      channels: CHANNELS,
      sampleWidth: SAMPLE_WIDTH,
      sampleRate: SAMPLE_RATE,
      pcmData: combinedPcm,
    }),
    chaptersMeta,
    totalMs: curMs,
    expectedChapters,
  };
}

export function buildMasterAndEncode(params: {
  chunks: TtsChunk[];
  chunkWavs: string[];
  cacheDir: string;
  outputDir: string;
  outputBasename: string;
  runCommand?: CommandRunner;
}): { outM4b: string; outMp3: string } {
  const {
    chunks,
    chunkWavs,
    cacheDir,
    outputDir,
    outputBasename,
    runCommand = defaultRunCommand,
  } = params;

  fs.mkdirSync(cacheDir, { recursive: true });
  const masterWav = path.join(cacheDir, "master.wav");
  const ffmetaPath = path.join(cacheDir, "chapters.ffmeta");

  const { masterWavBytes, chaptersMeta, totalMs, expectedChapters } = stitchMasterWav(
    chunks,
    chunkWavs,
  );
  writeFileAtomic(masterWav, masterWavBytes);

  const metaLines = [
    ";FFMETADATA1",
    `title=${escapeFfmeta(outputBasename)}`,
    "artist=Life in the UK Test (3rd Edition)",
    "album=Life in the UK Test Prep",
    "",
  ];
  for (const ch of chaptersMeta) {
    metaLines.push(
      "[CHAPTER]",
      "TIMEBASE=1/1000",
      `START=${ch.startMs}`,
      `END=${ch.endMs}`,
      `title=${escapeFfmeta(ch.title)}`,
      "",
    );
  }
  writeFileAtomic(ffmetaPath, metaLines.join("\n"));

  fs.mkdirSync(outputDir, { recursive: true });
  const outM4b = path.join(outputDir, `${outputBasename}.m4b`);
  const outMp3 = path.join(outputDir, `${outputBasename}.mp3`);

  runCommand("ffmpeg", [
    "-y",
    "-v",
    "error",
    "-i",
    masterWav,
    "-i",
    ffmetaPath,
    "-map",
    "0:a",
    "-map_metadata",
    "1",
    "-map_chapters",
    "1",
    "-c:a",
    "aac",
    "-b:a",
    "96k",
    "-movflags",
    "+faststart",
    "-f",
    "mp4",
    outM4b,
  ]);

  runCommand("ffmpeg", [
    "-y",
    "-v",
    "error",
    "-i",
    masterWav,
    "-i",
    ffmetaPath,
    "-map",
    "0:a",
    "-map_metadata",
    "1",
    "-map_chapters",
    "1",
    "-c:a",
    "libmp3lame",
    "-b:a",
    "128k",
    "-id3v2_version",
    "3",
    outMp3,
  ]);

  const masterDur = totalMs / 1000.0;
  for (const finalFile of [outM4b, outMp3]) {
    const stdout = runCommand("ffprobe", [
      "-v",
      "error",
      "-show_chapters",
      "-show_entries",
      "format=duration",
      "-of",
      "json",
      finalFile,
    ]);
    const info = JSON.parse(stdout) as {
      chapters?: unknown[];
      format?: { duration?: string };
    };
    const chCount = (info.chapters ?? []).length;
    const durS = Number.parseFloat(info.format?.duration ?? "0");
    if (chCount !== expectedChapters) {
      throw new Error(
        `${path.basename(finalFile)}: expected ${expectedChapters} chapters, got ${chCount}`,
      );
    }
    if (!Number.isFinite(durS) || Math.abs(durS - masterDur) > 0.5) {
      throw new Error(
        `${path.basename(finalFile)}: duration ${String(info.format?.duration ?? "missing")}s differs from master ${masterDur.toFixed(2)}s by >0.5s`,
      );
    }
  }

  return { outM4b, outMp3 };
}

export function estimateCostSummary(
  chunks: TtsChunk[],
  model: string,
  serviceTier: ServiceTier,
): CostSummary {
  const numChapters = new Set(chunks.map((c) => c.chapter_index)).size;
  const spokenCounts = chunks.map((c) => c.spoken_words);
  const totalSpoken = spokenCounts.reduce((acc, w) => acc + w, 0);
  const minSpoken = spokenCounts.length > 0 ? Math.min(...spokenCounts) : 0;
  const maxSpoken = spokenCounts.length > 0 ? Math.max(...spokenCounts) : 0;

  const pauseSec =
    (Math.max(0, numChapters - 1) * CHAPTER_PAUSE_MS +
      Math.max(0, chunks.length - numChapters) * SUBCHUNK_PAUSE_MS) /
    1000.0;
  const totalEstSec = chunks.reduce((acc, c) => acc + c.est_duration_sec, 0) + pauseSec;
  const totalEstMin = totalEstSec / 60.0;

  const estInTokens = Math.round(totalSpoken * 1.35);
  const estOutTokens = Math.round(totalEstSec * AUDIO_TOKENS_PER_SEC);
  const fallbackRates = { input: 0.25, output_audio: 4.5 };
  const rates =
    MODEL_PRICING_PER_1M[`${model}:${serviceTier}`] ??
    MODEL_PRICING_PER_1M[`${DEFAULT_MODEL}:flex`] ??
    fallbackRates;
  const estCostUsd =
    (estInTokens / 1e6) * rates.input + (estOutTokens / 1e6) * rates.output_audio;

  return {
    model,
    serviceTier,
    numChunks: chunks.length,
    numChapters,
    totalSpoken,
    minSpoken,
    maxSpoken,
    totalEstSec,
    totalEstMin,
    estInTokens,
    estOutTokens,
    estCostUsd,
  };
}

export function printDryRunSummary(
  chunks: TtsChunk[],
  model: string,
  serviceTier: ServiceTier,
): void {
  const s = estimateCostSummary(chunks, model, serviceTier);
  console.log(
    `DRY RUN: model=${s.model} service_tier=${s.serviceTier} chunks=${s.numChunks} chapters=${s.numChapters}`,
  );
  console.log(
    `Spoken words: total=${s.totalSpoken} min=${s.minSpoken} max=${s.maxSpoken} (hard limit=${HARD_MAX_WORDS})`,
  );
  console.log(`Estimated duration: ${s.totalEstMin.toFixed(1)} min (${Math.round(s.totalEstSec)}s)`);
  console.log(
    `Estimated Paid-tier (${s.serviceTier}) cost: $${s.estCostUsd.toFixed(2)} (~${s.estInTokens.toLocaleString("en-US")} input tokens, ~${s.estOutTokens.toLocaleString("en-US")} audio tokens)`,
  );
  console.log("\nChunk breakdown:");
  for (const c of chunks) {
    const mark = c.is_chapter_start ? "*" : " ";
    console.log(
      `  ${mark} ${c.chunk_id} | ch=${String(c.chapter_index).padStart(2, " ")} | blocks=${String(c.block_start).padStart(3, " ")}..${String(c.block_end).padStart(3, " ")} | spoken_words=${String(c.spoken_words).padStart(3, " ")} | est=${c.est_duration_sec.toFixed(1).padStart(5, " ")}s | ${c.chapter_title}`,
    );
  }
}

function parseIntFlag(raw: string, flagName: string): number {
  if (!/^-?\d+$/.test(raw)) {
    throw new Error(`Invalid integer for ${flagName}: ${raw}`);
  }
  return Number.parseInt(raw, 10);
}

function parseFloatFlag(raw: string, flagName: string): number {
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) {
    throw new Error(`Invalid number for ${flagName}: ${raw}`);
  }
  return parsed;
}

export function parseCliArgs(argv: string[] = process.argv.slice(2)): TtsCliOptions {
  const { values, tokens } = nodeParseArgs({
    args: argv,
    strict: true,
    allowPositionals: false,
    tokens: true,
    options: {
      "chapter-id": { type: "string", default: "chapter1" },
      "blocks-json": { type: "string", default: path.join(WORK_ROOT, "chapter1_blocks.json") },
      "chunks-json": { type: "string", default: path.join(WORK_ROOT, "chapter1_chunks.json") },
      "cache-root": { type: "string", default: path.join(WORK_ROOT, "chapter1_tts_cache") },
      "output-basename": { type: "string", default: "chapter1" },
      "output-dir": { type: "string", default: DEFAULT_OUTPUT_DIR },
      "dry-run": { type: "boolean", default: false },
      model: { type: "string", default: DEFAULT_MODEL },
      voice: { type: "string", default: "en-gb-training-2" },
      style: { type: "string", default: "" },
      "service-tier": { type: "string", default: "flex" },
      "fix-source-typos": { type: "boolean", default: true },
      "no-fix-source-typos": { type: "boolean", default: false },
      delay: { type: "string", default: "1.0" },
      timeout: { type: "string", default: "600.0" },
      "max-retries": { type: "string", default: "6" },
      "wpm-min": { type: "string", default: "95.0" },
      "wpm-max": { type: "string", default: "215.0" },
      "wpm-retries": { type: "string", default: "2" },
      "strict-wpm": { type: "boolean", default: true },
      "no-strict-wpm": { type: "boolean", default: false },
      force: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
  });

  // Preserve argparse BooleanOptionalAction last-flag-wins semantics.
  let fixSourceTypos = true;
  let strictWpm = true;
  for (const tok of tokens) {
    if (tok.kind !== "option") continue;
    if (tok.name === "fix-source-typos") fixSourceTypos = true;
    else if (tok.name === "no-fix-source-typos") fixSourceTypos = false;
    else if (tok.name === "strict-wpm") strictWpm = true;
    else if (tok.name === "no-strict-wpm") strictWpm = false;
  }

  const tierRaw = values["service-tier"];
  if (tierRaw !== "flex" && tierRaw !== "standard") {
    throw new Error(`Invalid --service-tier: ${tierRaw} (expected "flex" or "standard")`);
  }

  const delay = parseFloatFlag(values.delay, "--delay");
  const timeout = parseFloatFlag(values.timeout, "--timeout");
  const maxRetries = parseIntFlag(values["max-retries"], "--max-retries");
  const wpmMin = parseFloatFlag(values["wpm-min"], "--wpm-min");
  const wpmMax = parseFloatFlag(values["wpm-max"], "--wpm-max");
  const wpmRetries = parseIntFlag(values["wpm-retries"], "--wpm-retries");

  if (delay < 0) throw new Error(`--delay must be >= 0, got ${delay}`);
  if (timeout <= 0) throw new Error(`--timeout must be > 0, got ${timeout}`);
  if (maxRetries < 0) throw new Error(`--max-retries must be >= 0, got ${maxRetries}`);
  if (wpmMin <= 0) throw new Error(`--wpm-min must be > 0, got ${wpmMin}`);
  if (wpmMax <= wpmMin) throw new Error(`--wpm-max (${wpmMax}) must be > --wpm-min (${wpmMin})`);
  if (wpmRetries < 0) throw new Error(`--wpm-retries must be >= 0, got ${wpmRetries}`);

  return {
    chapterId: values["chapter-id"],
    blocksJson: values["blocks-json"],
    chunksJson: values["chunks-json"],
    cacheRoot: values["cache-root"],
    outputBasename: values["output-basename"],
    outputDir: values["output-dir"],
    dryRun: values["dry-run"],
    model: values.model,
    voice: values.voice,
    style: values.style,
    serviceTier: tierRaw,
    fixSourceTypos,
    delay,
    timeout,
    maxRetries,
    wpmMin,
    wpmMax,
    wpmRetries,
    strictWpm,
    force: values.force,
    help: values.help,
  };
}

export function formatHelp(): string {
  return [
    "usage: generate_chapter_audio.ts [options]",
    "",
    "Generate chapter audiobook via Gemini 3.8 TTS.",
    "",
    "options:",
    "  -h, --help                         show this help message and exit",
    "  --chapter-id ID                    chapter identifier (default: chapter1)",
    `  --blocks-json PATH                 blocks JSON path (default: ${path.join(WORK_ROOT, "chapter1_blocks.json")})`,
    `  --chunks-json PATH                 chunks JSON output path (default: ${path.join(WORK_ROOT, "chapter1_chunks.json")})`,
    `  --cache-root PATH                  TTS WAV cache root (default: ${path.join(WORK_ROOT, "chapter1_tts_cache")})`,
    "  --output-basename NAME             output file basename without extension (default: chapter1)",
    `  --output-dir PATH                  output directory (default: ${DEFAULT_OUTPUT_DIR})`,
    "  --dry-run                          print chunk plan and cost estimate without calling Gemini",
    `  --model MODEL                      TTS model ID (default: ${DEFAULT_MODEL})`,
    "  --voice VOICE                      voice ID (default: en-gb-training-2)",
    "  --style STYLE                      optional speech_metadata style instruction",
    "  --service-tier {flex,standard}     Gemini service tier (default: flex)",
    "  --fix-source-typos                 apply known source typo fixes (default: true)",
    "  --no-fix-source-typos              disable known source typo fixes",
    "  --delay SECONDS                    delay between requests (default: 1.0)",
    "  --timeout SECONDS                  request timeout in seconds (default: 600.0)",
    "  --max-retries N                    max API retries per chunk (default: 6)",
    "  --wpm-min N                        minimum accepted speaking rate (default: 95.0)",
    "  --wpm-max N                        maximum accepted speaking rate (default: 215.0)",
    "  --wpm-retries N                    max WPM regeneration attempts (default: 2)",
    "  --strict-wpm                       fail if WPM remains out of range (default: true)",
    "  --no-strict-wpm                    keep flagged audio if WPM remains out of range",
    "  --force                            ignore cached WAVs and regenerate",
  ].join("\n");
}

export async function main(argv: string[] = process.argv.slice(2)): Promise<void> {
  const args = parseCliArgs(argv);
  if (args.help) {
    console.log(formatHelp());
    return;
  }

  if (!fs.existsSync(args.blocksJson) || !fs.statSync(args.blocksJson).isFile()) {
    throw new Error(`Missing ${args.blocksJson}`);
  }

  const blocks = JSON.parse(fs.readFileSync(args.blocksJson, "utf-8")) as SourceBlock[];
  const chunks = buildChunks(blocks, args.fixSourceTypos);

  if (args.dryRun) {
    printDryRunSummary(chunks, args.model, args.serviceTier);
    return;
  }

  writeFileAtomic(args.chunksJson, `${JSON.stringify(chunks, null, 2)}\n`);

  const apiKey = resolveApiKey();
  if (!apiKey) {
    throw new Error("Gemini API key not found in GEMINI_API_KEY or ~/.config/gemini/api-key");
  }

  const client = createGenAIClient(apiKey, args.timeout);
  const voiceId = args.voice.trim();
  console.log(
    `Using chapter=${args.chapterId} model=${args.model} voice=${voiceId} service_tier=${args.serviceTier}`,
  );

  const cacheDir = path.join(args.cacheRoot, `${slugify(args.model)}_${slugify(voiceId)}`);
  fs.mkdirSync(cacheDir, { recursive: true });
  const manifestPath = path.join(cacheDir, "manifest.json");
  const manifest: Record<string, { hash: string } & WavStats> =
    fs.existsSync(manifestPath) && fs.statSync(manifestPath).isFile()
      ? (JSON.parse(fs.readFileSync(manifestPath, "utf-8")) as Record<
          string,
          { hash: string } & WavStats
        >)
      : {};

  const chunkWavs: string[] = [];
  const flaggedChunks: string[] = [];

  for (let idx = 0; idx < chunks.length; idx++) {
    const chunk = chunks[idx];
    if (!chunk) continue;
    const cid = chunk.chunk_id;
    const outWav = path.join(cacheDir, `${cid}.wav`);
    const cHash = computeChunkHash(args.model, voiceId, args.style, chunk.text);
    const cached = manifest[cid];

    if (
      !args.force &&
      cached &&
      cached.hash === cHash &&
      fs.existsSync(outWav) &&
      fs.statSync(outWav).isFile()
    ) {
      const stats = inspectWav(outWav, chunk.spoken_words);
      console.log(
        `[${idx + 1}/${chunks.length}] CACHED ${cid}: ${stats.duration_sec.toFixed(1)}s (${stats.wpm.toFixed(1)} WPM)`,
      );
      chunkWavs.push(outWav);
      continue;
    }

    console.log(
      `[${idx + 1}/${chunks.length}] SYNTH ${cid} (ch ${chunk.chapter_index}, ${chunk.spoken_words} words)...`,
    );
    const stats = await synthesizeChunkWithRetries({
      client,
      model: args.model,
      voiceId,
      style: args.style,
      serviceTier: args.serviceTier,
      chunk,
      outWav,
      maxRetries: args.maxRetries,
      wpmMin: args.wpmMin,
      wpmMax: args.wpmMax,
      wpmRetries: args.wpmRetries,
      strictWpm: args.strictWpm,
      timeoutSec: args.timeout,
    });
    if (stats.wpm_flagged) {
      flaggedChunks.push(cid);
    }

    manifest[cid] = { hash: cHash, ...stats };
    writeFileAtomic(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);
    console.log(
      `  OK ${cid}: ${stats.duration_sec.toFixed(1)}s (${stats.wpm.toFixed(1)} WPM)`,
    );
    chunkWavs.push(outWav);

    if (idx < chunks.length - 1 && args.delay > 0) {
      await defaultSleep(args.delay);
    }
  }

  const { outM4b, outMp3 } = buildMasterAndEncode({
    chunks,
    chunkWavs,
    cacheDir,
    outputDir: args.outputDir,
    outputBasename: args.outputBasename,
  });
  console.log(`\nDONE:\n  M4B: ${outM4b}\n  MP3: ${outMp3}`);
  if (flaggedChunks.length > 0) {
    console.error(`FLAGGED WPM CHUNKS: ${JSON.stringify(flaggedChunks)}`);
  }
}

if (import.meta.main) {
  await main();
}
