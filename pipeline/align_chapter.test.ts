import { afterEach, describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  type AlignGenAIClient,
  CHAPTER_PAUSE_FRAMES,
  type ChunkSpec,
  SAMPLE_RATE,
  SUBCHUNK_PAUSE_FRAMES,
  SlidingTPMPacer,
  type TranscribeResponseLike,
  alignChunkWords,
  buildAlignedReaderJson,
  computeChunkOffsets,
  createGenAIClient,
  encodeWav,
  extractWordAnnotations,
  getMatchingBlocks,
  isPermanentApiError,
  normalizeWord,
  parseCliArgs,
  parseOffsetSeconds,
  parseRetryAfter,
  parseWav,
  splitSentences,
  splitWavAtSilence,
  tokenizeBlockWords,
  transcribeChunk,
  transcribeSegment,
  updateChaptersRegistry,
} from "./align_chapter";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function makeSineWavBytes(
  frames: number,
  sampleRate: number = SAMPLE_RATE,
  amplitude: number = 4000,
): Uint8Array {
  const pcm = new Uint8Array(frames * 2);
  const view = new DataView(pcm.buffer);
  for (let i = 0; i < frames; i++) {
    const sample = Math.round(Math.sin((2 * Math.PI * 440 * i) / sampleRate) * amplitude);
    view.setInt16(i * 2, sample, true);
  }
  return encodeWav({ channels: 1, sampleWidth: 2, sampleRate, pcmData: pcm });
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe("WAV parsing, encoding, and silence splitting", () => {
  test("round-trips PCM16 mono WAV and skips odd-sized extra chunks", () => {
    const base = makeSineWavBytes(2400);
    const viewBase = new DataView(base.buffer, base.byteOffset, base.byteLength);
    const dataSize = viewBase.getUint32(40, true);
    const pcm = base.subarray(44, 44 + dataSize);

    // Insert a 3-byte "JUNK" chunk (requires 1 padding byte) before "data"
    const junk = new Uint8Array(12);
    junk.set([0x4a, 0x55, 0x4e, 0x4b], 0);
    new DataView(junk.buffer).setUint32(4, 3, true);
    junk.set([1, 2, 3, 0], 8);

    const combined = new Uint8Array(36 + junk.byteLength + 8 + pcm.byteLength);
    combined.set(base.subarray(0, 36), 0);
    combined.set(junk, 36);
    combined.set(base.subarray(36), 36 + junk.byteLength);
    new DataView(combined.buffer).setUint32(4, combined.byteLength - 8, true);

    const parsed = parseWav(combined);
    expect(parsed.channels).toBe(1);
    expect(parsed.sampleWidth).toBe(2);
    expect(parsed.sampleRate).toBe(SAMPLE_RATE);
    expect(parsed.numFrames).toBe(2400);
    expect(parsed.pcmData.byteLength).toBe(4800);
  });

  test("rejects invalid or truncated WAV buffers", () => {
    expect(() => parseWav(new Uint8Array([1, 2, 3]))).toThrow("too short");
    expect(() => parseWav(new TextEncoder().encode("NOTARIFFWAVE1234"))).toThrow("Invalid WAV header");
    const valid = makeSineWavBytes(100);
    expect(() => parseWav(valid.subarray(0, 60))).toThrow("Truncated WAV chunk");
  });

  test("splitWavAtSilence returns original path when duration <= maxSegSec", () => {
    const dir = makeTempDir("align-split-short-");
    const wavPath = path.join(dir, "short.wav");
    fs.writeFileSync(wavPath, makeSineWavBytes(SAMPLE_RATE * 2));
    const segments = splitWavAtSilence(wavPath, path.join(dir, "out"), 5);
    expect(segments).toEqual([{ path: wavPath, offsetSec: 0 }]);
  });

  test("splitWavAtSilence splits near quietest 200ms silence gap in middle window", () => {
    const dir = makeTempDir("align-split-long-");
    const totalSec = 4;
    const sampleRate = 1000;
    const frames = totalSec * sampleRate;
    const pcm = new Uint8Array(frames * 2);
    const view = new DataView(pcm.buffer);
    // Loud everywhere except a 250ms silence gap centered at 2.2s (55%, inside [40%, 60%])
    for (let i = 0; i < frames; i++) {
      const t = i / sampleRate;
      const inGap = t >= 2.075 && t <= 2.325;
      view.setInt16(i * 2, inGap ? 0 : 12000, true);
    }
    const wavPath = path.join(dir, "long.wav");
    fs.writeFileSync(wavPath, encodeWav({ channels: 1, sampleWidth: 2, sampleRate, pcmData: pcm }));

    const outDir = path.join(dir, "parts");
    const segments = splitWavAtSilence(wavPath, outDir, 2.5);
    expect(segments).toHaveLength(2);
    expect(segments[0]?.offsetSec).toBe(0);
    const splitSec = segments[1]?.offsetSec ?? 0;
    expect(splitSec).toBeGreaterThanOrEqual(2.05);
    expect(splitSec).toBeLessThanOrEqual(2.35);

    const p0 = parseWav(fs.readFileSync(segments[0]?.path ?? ""));
    const p1 = parseWav(fs.readFileSync(segments[1]?.path ?? ""));
    expect(p0.numFrames + p1.numFrames).toBe(frames);
  });
});

describe("Chunk offsets, text normalization, and sentence splitting", () => {
  test("computeChunkOffsets matches chapter/subchunk pauses and detects master mismatch", () => {
    const dir = makeTempDir("align-off-");
    fs.writeFileSync(path.join(dir, "c0.wav"), makeSineWavBytes(SAMPLE_RATE));
    fs.writeFileSync(path.join(dir, "c1.wav"), makeSineWavBytes(SAMPLE_RATE));
    fs.writeFileSync(path.join(dir, "c2.wav"), makeSineWavBytes(SAMPLE_RATE));

    const chunks: ChunkSpec[] = [
      { chunk_id: "c0", is_chapter_start: true, block_indices: [0] },
      { chunk_id: "c1", is_chapter_start: false, block_indices: [1] },
      { chunk_id: "c2", is_chapter_start: true, block_indices: [2] },
    ];

    const offsets = computeChunkOffsets(chunks, dir);
    expect(offsets[0]?.start).toBe(0);
    expect(offsets[0]?.end).toBe(1);
    const subPause = SUBCHUNK_PAUSE_FRAMES / SAMPLE_RATE;
    const chPause = CHAPTER_PAUSE_FRAMES / SAMPLE_RATE;
    expect(offsets[1]?.start).toBeCloseTo(1 + subPause, 5);
    expect(offsets[2]?.start).toBeCloseTo(2 + subPause + chPause, 5);

    // Write a mismatched master.wav
    fs.writeFileSync(path.join(dir, "master.wav"), makeSineWavBytes(SAMPLE_RATE));
    expect(() => computeChunkOffsets(chunks, dir)).toThrow("mismatches master.wav");
  });

  test("normalizeWord, splitSentences, and tokenizeBlockWords handle UK text cleanly", () => {
    expect(normalizeWord("St. Patrick’s!")).toBe("stpatricks");
    expect(splitSentences("Dr. Smith visited the UK. He stayed in London.", "p")).toEqual([
      [0, 25],
      [26, 46],
    ]);
    expect(splitSentences("• Bullet item one. Second sentence.", "p")).toEqual([[2, 35]]);
    expect(splitSentences("Chapter One. Overview.", "h2")).toEqual([[0, 22]]);
    expect(tokenizeBlockWords("• St. George’s — day!")).toEqual([
      { start: 2, end: 5, norm: "st" },
      { start: 6, end: 14, norm: "georges" },
      { start: 17, end: 21, norm: "day" },
    ]);
  });

  test("parseOffsetSeconds and parseRetryAfter parse supported formats and reject non-finite values", () => {
    expect(parseOffsetSeconds(null)).toBe(0);
    expect(parseOffsetSeconds(1.5)).toBe(1.5);
    expect(parseOffsetSeconds("2.345s")).toBe(2.345);
    expect(parseOffsetSeconds({ total_seconds: () => 4.2 })).toBe(4.2);
    expect(parseOffsetSeconds({ totalSeconds: () => 7.1 })).toBe(7.1);
    expect(() => parseOffsetSeconds("not-a-number")).toThrow("Invalid offset seconds");
    expect(() => parseOffsetSeconds(Number.NaN)).toThrow("Invalid offset seconds");
    expect(() => parseOffsetSeconds(Number.POSITIVE_INFINITY)).toThrow("Invalid offset seconds");

    expect(parseRetryAfter("Please retry in 1m12.5s.")).toBeCloseTo(72.5, 5);
    expect(parseRetryAfter("retry in 8.2s")).toBeCloseTo(8.2, 5);
    expect(parseRetryAfter("transient network reset")).toBeNull();
  });
});

describe("Annotation extraction, SequenceMatcher, and alignment", () => {
  test("extractWordAnnotations enforces monotonicity and clamps inverted end times", () => {
    const response: TranscribeResponseLike = {
      steps: [
        {
          content: [
            {
              annotations: [
                { type: "other", text: "ignored" },
                { type: "word_info", text: "Hello", start_offset: "1.0s", end_offset: "0.8s" },
                { type: "word_info", text: "world!", start_offset: "4.0s", end_offset: "4.5s" },
                { type: "word_info", text: "jumpback", start_offset: "1.0s", end_offset: "1.2s" },
                { type: "word_info", text: "...", start_offset: "4.6s", end_offset: "4.7s" },
                { type: "word_info", text: "again", start_offset: "4.8s", end_offset: "5.2s" },
              ],
            },
          ],
        },
      ],
    };

    const { words, rawCount } = extractWordAnnotations(response);
    expect(rawCount).toBe(5);
    expect(words).toEqual([
      { text: "Hello", norm: "hello", start: 1.0, end: 1.0 },
      { text: "world!", norm: "world", start: 4.0, end: 4.5 },
      { text: "again", norm: "again", start: 4.8, end: 5.2 },
    ]);
  });

  test("getMatchingBlocks merges adjacent blocks and emits sentinel", () => {
    const blocks = getMatchingBlocks(
      ["the", "united", "kingdom", "is", "here"],
      ["the", "united", "kingdom", "was", "here"],
    );
    expect(blocks).toEqual([
      { a: 0, b: 0, size: 3 },
      { a: 4, b: 4, size: 1 },
      { a: 5, b: 5, size: 0 },
    ]);
    expect(getMatchingBlocks([], ["a"])).toEqual([{ a: 0, b: 1, size: 0 }]);
  });

  test("alignChunkWords interpolates unmatched gaps monotonically inside chunk bounds", () => {
    const { timings, matchedCount } = alignChunkWords(
      ["the", "united", "kingdom", "today"],
      [
        { text: "the", norm: "the", start: 0.2, end: 0.4 },
        { text: "today", norm: "today", start: 1.6, end: 1.9 },
      ],
      10.0,
      12.0,
    );
    expect(matchedCount).toBe(2);
    expect(timings).toEqual([
      [10.2, 10.4],
      [10.4, 11.0],
      [11.0, 11.6],
      [11.6, 11.9],
    ]);
  });

  test("buildAlignedReaderJson builds chapters and enforces match-rate thresholds", () => {
    const blocks = [
      { index: 0, chapter_index: 0, chapter_title: "Intro", tag: "h1", text: "Life in the UK" },
      { index: 1, chapter_index: 1, chapter_title: "Values", tag: "h2", text: "Fundamental values" },
      { index: 2, chapter_index: 1, chapter_title: "Values", tag: "p", text: "Democracy matters." },
    ];
    const chunks: ChunkSpec[] = [
      { chunk_id: "chunk_000", is_chapter_start: true, block_indices: [0] },
      { chunk_id: "chunk_001", is_chapter_start: true, block_indices: [1, 2] },
    ];
    const offsets = [
      { chunk_id: "chunk_000", wav_path: "/tmp/0.wav", start: 0, end: 2, duration: 2 },
      { chunk_id: "chunk_001", wav_path: "/tmp/1.wav", start: 3.2, end: 6.2, duration: 3 },
    ];
    const asrByChunk = {
      chunk_000: [
        { text: "Life", norm: "life", start: 0.1, end: 0.4 },
        { text: "in", norm: "in", start: 0.4, end: 0.5 },
        { text: "the", norm: "the", start: 0.5, end: 0.7 },
        { text: "UK", norm: "uk", start: 0.7, end: 1.0 },
      ],
      chunk_001: [
        { text: "Fundamental", norm: "fundamental", start: 0.1, end: 0.6 },
        { text: "values", norm: "values", start: 0.6, end: 1.0 },
        { text: "Democracy", norm: "democracy", start: 1.2, end: 1.8 },
        { text: "matters", norm: "matters", start: 1.8, end: 2.3 },
      ],
    };

    const { readerDoc, stats } = buildAlignedReaderJson({
      chapterId: "chapter1",
      blocks,
      chunks,
      offsets,
      asrByChunk,
      audioUrl: "/audio/chapter1.mp3",
    });

    expect(readerDoc.chapters).toEqual([
      { index: 0, title: "Introduction", start: 0, end: 3.3, blockIndex: 0 },
      { index: 1, title: "1. Values", start: 3.3, end: 6.2, blockIndex: 1 },
    ]);
    expect(stats.overall_match_pct).toBe(100);

    expect(() =>
      buildAlignedReaderJson({
        chapterId: "chapter1",
        blocks,
        chunks,
        offsets,
        asrByChunk: { ...asrByChunk, chunk_000: [{ text: "wrong", norm: "wrong", start: 0, end: 0.2 }] },
        audioUrl: "/audio/chapter1.mp3",
      }),
    ).toThrow("< 50%");
  });

  test("updateChaptersRegistry upserts cleanly and sorts by id", () => {
    const dir = makeTempDir("align-reg-");
    const regPath = path.join(dir, "chapters.json");

    updateChaptersRegistry({
      registryPath: regPath,
      chapterId: "chapter2",
      title: "Chapter Two",
      dataUrl: "/data/chapter2.json",
      audioUrl: "/audio/chapter2.mp3",
    });
    updateChaptersRegistry({
      registryPath: regPath,
      chapterId: "chapter1",
      title: "Chapter One",
      dataUrl: "/data/chapter1.json",
      audioUrl: "/audio/chapter1.mp3",
      m4bUrl: "/audio/chapter1.m4b",
      m4bFilename: "Life-in-the-UK-Ch1.m4b",
    });
    updateChaptersRegistry({
      registryPath: regPath,
      chapterId: "chapter2",
      title: "Chapter Two Updated",
      dataUrl: "/data/chapter2.json",
      audioUrl: "/audio/chapter2.mp3",
    });

    const entries = JSON.parse(fs.readFileSync(regPath, "utf-8")) as Array<Record<string, unknown>>;
    expect(entries).toEqual([
      {
        id: "chapter1",
        title: "Chapter One",
        dataUrl: "/data/chapter1.json",
        audioUrl: "/audio/chapter1.mp3",
        m4bUrl: "/audio/chapter1.m4b",
        m4bFilename: "Life-in-the-UK-Ch1.m4b",
      },
      {
        id: "chapter2",
        title: "Chapter Two Updated",
        dataUrl: "/data/chapter2.json",
        audioUrl: "/audio/chapter2.mp3",
      },
    ]);
  });
});

describe("SlidingTPMPacer and mocked Gemini transcription", () => {
  test("SlidingTPMPacer waits until oldest event exits window", async () => {
    let now = 0;
    const sleeps: number[] = [];
    const pacer = new SlidingTPMPacer(
      100,
      60,
      () => now,
      async (secs) => {
        sleeps.push(secs);
        now += secs;
      },
    );

    await pacer.acquire(80);
    await pacer.acquire(50);
    expect(sleeps).toEqual([60.5]);
  });

  test("transcribeSegment retries transient error, cleans up uploaded file, and passes v1beta config", async () => {
    const dir = makeTempDir("align-tx-");
    const wavPath = path.join(dir, "seg.wav");
    fs.writeFileSync(wavPath, makeSineWavBytes(SAMPLE_RATE * 2));

    let calls = 0;
    const deleted: string[] = [];
    const sleeps: number[] = [];
    const capturedRequests: unknown[] = [];
    const capturedFfmpeg: string[][] = [];

    const mockClient: AlignGenAIClient = {
      files: {
        upload: async () => ({
          uri: "https://generativelanguage.googleapis.com/v1beta/files/mock-1",
          mimeType: "audio/mp3",
          name: `files/mock-${calls + 1}`,
        }),
        delete: async ({ name }) => {
          deleted.push(name);
        },
      },
      interactions: {
        create: async (params, options) => {
          calls += 1;
          capturedRequests.push({ params, options });
          if (calls === 1) {
            throw new Error("429 Resource exhausted. Please retry in 3s.");
          }
          return {
            steps: [
              {
                content: [
                  {
                    annotations: [
                      { type: "word_info", text: "Hello", start_offset: "0.1s", end_offset: "0.4s" },
                      { type: "word_info", text: "Britain", start_offset: "0.5s", end_offset: "0.9s" },
                    ],
                  },
                ],
              },
            ],
          };
        },
      },
    };

    const words = await transcribeSegment({
      client: mockClient,
      segLabel: "chunk_000",
      wavPath,
      pacer: new SlidingTPMPacer(10000, 60, () => 0, async () => {}),
      sleepFn: async (s) => {
        sleeps.push(s);
      },
      ffmpegRunner: (args) => {
        capturedFfmpeg.push(args);
        const outPath = args[args.length - 1];
        if (outPath) fs.writeFileSync(outPath, "fake-mp3");
      },
    });

    expect(words).toEqual([
      { text: "Hello", norm: "hello", start: 0.1, end: 0.4 },
      { text: "Britain", norm: "britain", start: 0.5, end: 0.9 },
    ]);
    expect(calls).toBe(2);
    expect(sleeps).toEqual([5]);
    expect(deleted).toEqual(["files/mock-1", "files/mock-2"]);
    expect(capturedFfmpeg).toHaveLength(1);
    expect(capturedRequests[1]).toEqual({
      params: {
        model: "gemini-3.5-transcribe",
        input: [
          {
            type: "audio",
            uri: "https://generativelanguage.googleapis.com/v1beta/files/mock-1",
            mime_type: "audio/mp3",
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
      options: { timeout_ms: 120_000 },
    });
  });

  test("transcribeSegment aborts immediately on daily quota errors and deletes file", async () => {
    const dir = makeTempDir("align-quota-");
    const wavPath = path.join(dir, "seg.wav");
    fs.writeFileSync(wavPath, makeSineWavBytes(SAMPLE_RATE));

    let calls = 0;
    const deleted: string[] = [];
    const mockClient: AlignGenAIClient = {
      files: {
        upload: async () => ({ uri: "uri://x", mimeType: "audio/mp3", name: "files/q1" }),
        delete: async ({ name }) => {
          deleted.push(name);
        },
      },
      interactions: {
        create: async () => {
          calls += 1;
          throw new Error("Quota exceeded for requests per day");
        },
      },
    };

    await expect(
      transcribeSegment({
        client: mockClient,
        segLabel: "chunk_q",
        wavPath,
        pacer: new SlidingTPMPacer(),
        ffmpegRunner: (args) => {
          const outPath = args[args.length - 1];
          if (outPath) fs.writeFileSync(outPath, "fake-mp3");
        },
      }),
    ).rejects.toThrow("daily quota limit");
    expect(calls).toBe(1);
    expect(deleted).toEqual(["files/q1"]);
  });

  test("transcribeSegment fails fast on permanent 4xx errors and caps retry-after sleep at 75s", async () => {
    const dir = makeTempDir("align-perm-");
    const wavPath = path.join(dir, "seg.wav");
    fs.writeFileSync(wavPath, makeSineWavBytes(SAMPLE_RATE));

    expect(isPermanentApiError({ status: 400, message: "bad" })).toBe(true);
    expect(isPermanentApiError(new Error("403 Forbidden"))).toBe(true);
    expect(isPermanentApiError(new Error("404 Not Found"))).toBe(true);
    expect(isPermanentApiError(new Error("429 Too Many Requests"))).toBe(false);

    let permCalls = 0;
    const permClient: AlignGenAIClient = {
      files: {
        upload: async () => ({ uri: "uri://x", mimeType: "audio/mp3", name: "files/p1" }),
        delete: async () => {},
      },
      interactions: {
        create: async () => {
          permCalls += 1;
          const err = new Error("Request rejected") as Error & { status: number };
          err.status = 401;
          throw err;
        },
      },
    };

    await expect(
      transcribeSegment({
        client: permClient,
        segLabel: "chunk_perm",
        wavPath,
        pacer: new SlidingTPMPacer(),
        maxRetries: 3,
        ffmpegRunner: (args) => {
          const outPath = args[args.length - 1];
          if (outPath) fs.writeFileSync(outPath, "fake-mp3");
        },
      }),
    ).rejects.toThrow("permanent API error");
    expect(permCalls).toBe(1);

    const sleeps: number[] = [];
    let capCalls = 0;
    const capClient: AlignGenAIClient = {
      files: {
        upload: async () => ({ uri: "uri://x", mimeType: "audio/mp3", name: "files/c1" }),
        delete: async () => {},
      },
      interactions: {
        create: async () => {
          capCalls += 1;
          if (capCalls === 1) {
            throw new Error("429 Please retry in 5m0s.");
          }
          return {
            steps: [
              {
                content: [
                  {
                    annotations: [
                      { type: "word_info", text: "Ok", start_offset: "0.1s", end_offset: "0.3s" },
                    ],
                  },
                ],
              },
            ],
          };
        },
      },
    };

    await transcribeSegment({
      client: capClient,
      segLabel: "chunk_cap",
      wavPath,
      pacer: new SlidingTPMPacer(10000, 60, () => 0, async () => {}),
      sleepFn: async (s) => {
        sleeps.push(s);
      },
      ffmpegRunner: (args) => {
        const outPath = args[args.length - 1];
        if (outPath) fs.writeFileSync(outPath, "fake-mp3");
      },
    });
    expect(sleeps).toEqual([75]);
  });

  test("createGenAIClient disables SDK internal retries on HTTP 429", async () => {
    const origFetch = globalThis.fetch;
    let fetchCalls = 0;
    globalThis.fetch = (async () => {
      fetchCalls += 1;
      return new Response(
        JSON.stringify({ error: { code: 429, message: "rate limited" } }),
        { status: 429, headers: { "content-type": "application/json" } },
      );
    }) as unknown as typeof fetch;
    try {
      const client = createGenAIClient("test-key");
      await expect(
        client.interactions.create(
          {
            model: "gemini-3.5-transcribe",
            input: [{ type: "audio", uri: "https://example.com/a.mp3", mime_type: "audio/mp3" }],
            generation_config: {
              transcription_config: {
                language_codes: ["en-GB"],
                mode: { type: "verbatim", timestamp_granularities: ["word"] },
              },
            },
            store: false,
          },
          { timeout_ms: 5_000 },
        ),
      ).rejects.toThrow();
      expect(fetchCalls).toBe(1);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  test("transcribeChunk reads existing JSON cache without invoking client", async () => {
    const dir = makeTempDir("align-cache-");
    const cachePath = path.join(dir, "chunk_000.json");
    const cached = [{ text: "Cached", norm: "cached", start: 0.1, end: 0.5 }];
    fs.writeFileSync(cachePath, JSON.stringify(cached));

    const neverClient: AlignGenAIClient = {
      files: {
        upload: async () => {
          throw new Error("should not upload");
        },
        delete: async () => {
          throw new Error("should not delete");
        },
      },
      interactions: {
        create: async () => {
          throw new Error("should not call interactions");
        },
      },
    };

    const result = await transcribeChunk({
      client: neverClient,
      chunkId: "chunk_000",
      wavPath: path.join(dir, "missing.wav"),
      cachePath,
      pacer: new SlidingTPMPacer(),
    });
    expect(result).toEqual(cached);
  });
});

describe("align_chapter CLI argument parsing", () => {
  test("parses defaults, overrides, and rejects invalid integers", () => {
    const defaults = parseCliArgs([]);
    expect(defaults.chapterId).toBe("chapter1");
    expect(defaults.workers).toBe(1);
    expect(defaults.maxChunks).toBe(0);
    expect(defaults.help).toBe(false);

    const parsed = parseCliArgs([
      "--chapter-id",
      "chapter3",
      "--workers",
      "4",
      "--max-chunks",
      "2",
      "--m4b-filename",
      "ch3.m4b",
    ]);
    expect(parsed.chapterId).toBe("chapter3");
    expect(parsed.workers).toBe(4);
    expect(parsed.maxChunks).toBe(2);
    expect(parsed.m4bFilename).toBe("ch3.m4b");

    expect(parseCliArgs(["--help"]).help).toBe(true);
    expect(() => parseCliArgs(["--workers", "0"])).toThrow(">= 1");
    expect(() => parseCliArgs(["--max-chunks", "abc"])).toThrow("Invalid integer");
  });
});
