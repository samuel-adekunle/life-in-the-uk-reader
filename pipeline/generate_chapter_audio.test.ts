import { afterEach, describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  SAMPLE_RATE,
  type SourceBlock,
  type TtsChunk,
  type TtsGenAIClient,
  type TtsInteractionRequest,
  applySpeechFixes,
  buildChunks,
  buildMasterAndEncode,
  computeChunkHash,
  countSpokenWords,
  createGenAIClient,
  encodeWav,
  escapeFfmeta,
  estimateCostSummary,
  formatHeadingForSpeech,
  formatUnitBlocks,
  inspectWav,
  isPermanentApiError,
  main,
  parseCliArgs,
  parseRetryAfter,
  parseWav,
  slugify,
  stitchMasterWav,
  synthesizeChunkWithRetries,
} from "./generate_chapter_audio";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function makeSilentWav(durationSec: number, sampleRate: number = SAMPLE_RATE): Uint8Array {
  const frames = Math.round(durationSec * sampleRate);
  return encodeWav({
    channels: 1,
    sampleWidth: 2,
    sampleRate,
    pcmData: new Uint8Array(frames * 2),
  });
}

function makeSampleBlocks(count: number, wordsPerBlock: number, chapterIndex: number = 1): SourceBlock[] {
  const blocks: SourceBlock[] = [];
  for (let i = 0; i < count; i++) {
    const text = Array.from({ length: wordsPerBlock }, (_, k) => `word${i}_${k}`).join(" ") + ".";
    blocks.push({
      index: i,
      chapter_index: chapterIndex,
      chapter_title: chapterIndex === 0 ? "Preface" : "The Values and Principles",
      tag: i === 0 ? "h2" : "p",
      text,
      words: wordsPerBlock,
    });
  }
  return blocks;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe("Speech formatting, utilities, and cache hashing", () => {
  test("applySpeechFixes, countSpokenWords, formatHeadingForSpeech, slugify, escapeFfmeta", () => {
    expect(applySpeechFixes("Antigua y Barbuda and Trinidad y Tobago. Send her victorious,", true)).toBe(
      "Antigua and Barbuda and Trinidad and Tobago. Send him victorious,",
    );
    expect(applySpeechFixes("Antigua y Barbuda", false)).toBe("Antigua y Barbuda");

    expect(countSpokenWords("Hello <short pause> world • item <long pause> end")).toBe(4);
    expect(formatHeadingForSpeech("Chapter 1", "h1")).toBe("Chapter 1. <long pause>");
    expect(formatHeadingForSpeech("Why?", "h3")).toBe("Why? <short pause>");
    expect(slugify("gemini-3.8/flash tts!")).toBe("gemini-3.8_flash_tts");
    expect(escapeFfmeta("A=B;C#D\\E\nF")).toBe("A\\=B\\;C\\#D\\\\E\\\nF");
    expect(parseRetryAfter("retry in 2m5.5s")).toBeCloseTo(125.5, 5);
  });

  test("computeChunkHash matches Python json.dumps(..., sort_keys=True) SHA-256 prefix", () => {
    // Expected digest computed from:
    // hashlib.sha256(json.dumps({"model": "gemini-3.8-flash-tts", "voice": "en-gb-training-2", "style": "", "text": "It\u2019s ready."}, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    const payload = '{"model": "gemini-3.8-flash-tts", "style": "", "text": "It\\u2019s ready.", "voice": "en-gb-training-2"}';
    const expected = new Bun.CryptoHasher("sha256").update(payload).digest("hex").slice(0, 16);
    expect(computeChunkHash("gemini-3.8-flash-tts", "en-gb-training-2", "", "It’s ready.")).toBe(
      expected,
    );
  });

  test("formatUnitBlocks handles Commonwealth, Population table, poem stanza, and bullet runs", () => {
    const cw: SourceBlock[] = [
      { index: 0, chapter_index: 1, chapter_title: "T", tag: "h4", text: "Commonwealth members", words: 2 },
      ...Array.from({ length: 12 }, (_, i) => ({
        index: i + 1,
        chapter_index: 1,
        chapter_title: "T",
        tag: "p",
        text: i === 0 ? "Antigua y Barbuda" : `Country${i}`,
        words: 1,
      })),
    ];
    const cwText = formatUnitBlocks(cw, true);
    expect(cwText).toContain("Commonwealth members. <short pause>\nAntigua and Barbuda, Country1");
    expect(cwText).toContain(". <short pause> Country10, Country11.");

    const pop: SourceBlock[] = [
      { index: 0, chapter_index: 1, chapter_title: "T", tag: "h4", text: "Population growth in the UK", words: 5 },
      { index: 1, chapter_index: 1, chapter_title: "T", tag: "p", text: "Year Population", words: 2 },
      { index: 2, chapter_index: 1, chapter_title: "T", tag: "p", text: "1901 38 million", words: 3 },
      { index: 3, chapter_index: 1, chapter_title: "T", tag: "p", text: "Source: ONS", words: 2 },
    ];
    expect(formatUnitBlocks(pop, true)).toBe(
      "Population growth in the UK. <short pause>\n1901: 38 million. <short pause>\nSource: ONS.",
    );

    const poem: SourceBlock[] = [
      { index: 0, chapter_index: 1, chapter_title: "T", tag: "p", text: "‘Once more unto the breach", words: 5 },
      { index: 1, chapter_index: 1, chapter_title: "T", tag: "p", text: "dear friends’", words: 2 },
      { index: 2, chapter_index: 1, chapter_title: "T", tag: "p", text: "(Shakespeare)", words: 1 },
    ];
    expect(formatUnitBlocks(poem, true)).toBe(
      "‘Once more unto the breach\ndear friends’\n<short pause> (Shakespeare). <short pause>",
    );

    const bullets: SourceBlock[] = [
      { index: 0, chapter_index: 1, chapter_title: "T", tag: "p", text: "• respect the law or", words: 4 },
      { index: 1, chapter_index: 1, chapter_title: "T", tag: "p", text: "• treat others fairly", words: 3 },
    ];
    expect(formatUnitBlocks(bullets, true)).toBe(
      "respect the law or <short pause> treat others fairly.",
    );
  });
});

describe("Chunking and cost estimation", () => {
  test("buildChunks produces balanced contiguous chunks covering all blocks", () => {
    const blocks = makeSampleBlocks(12, 110, 1);
    const chunks = buildChunks(blocks, true);
    expect(chunks.length).toBeGreaterThanOrEqual(2);
    expect(chunks[0]?.is_chapter_start).toBe(true);
    expect(chunks[1]?.is_chapter_start).toBe(false);
    const flattened = chunks.flatMap((c) => c.block_indices);
    expect(flattened).toEqual(Array.from({ length: 12 }, (_, i) => i));
    for (const ch of chunks) {
      expect(ch.spoken_words).toBeLessThanOrEqual(700);
    }
  });

  test("estimateCostSummary applies flex vs standard pricing across flash and flash-lite", () => {
    const chunks = buildChunks(makeSampleBlocks(3, 100, 1), true);
    const flex = estimateCostSummary(chunks, "gemini-3.8-flash-tts", "flex");
    const std = estimateCostSummary(chunks, "gemini-3.8-flash-tts", "standard");
    const liteFlex = estimateCostSummary(chunks, "gemini-3.8-flash-lite-tts", "flex");
    const liteStd = estimateCostSummary(chunks, "gemini-3.8-flash-lite-tts", "standard");

    expect(std.estCostUsd).toBeCloseTo(flex.estCostUsd * 2, 8);
    expect(liteStd.estCostUsd).toBeCloseTo(liteFlex.estCostUsd * 2, 8);
    expect(liteFlex.estCostUsd).toBeLessThan(flex.estCostUsd);
    expect(flex.totalSpoken).toBe(300);
    expect(flex.totalEstSec).toBeCloseTo(120, 1);
  });
});

describe("WAV inspection, master stitching, and encoding", () => {
  test("inspectWav validates format and computes duration + WPM", () => {
    const dir = makeTempDir("tts-wav-");
    const wavPath = path.join(dir, "ok.wav");
    fs.writeFileSync(wavPath, makeSilentWav(2.0));
    const stats = inspectWav(wavPath, 5);
    expect(stats.frames).toBe(48000);
    expect(stats.duration_sec).toBeCloseTo(2.0, 5);
    expect(stats.wpm).toBeCloseTo(150, 5);

    const badPath = path.join(dir, "bad.wav");
    fs.writeFileSync(badPath, makeSilentWav(1.0, 16000));
    expect(() => inspectWav(badPath, 2)).toThrow("unexpected WAV params");
  });

  test("stitchMasterWav inserts chapter and subchunk silences and derives chapter names", () => {
    const dir = makeTempDir("tts-stitch-");
    const w0 = path.join(dir, "c0.wav");
    const w1 = path.join(dir, "c1.wav");
    const w2 = path.join(dir, "c2.wav");
    fs.writeFileSync(w0, makeSilentWav(1.0));
    fs.writeFileSync(w1, makeSilentWav(1.0));
    fs.writeFileSync(w2, makeSilentWav(1.0));

    const chunks: TtsChunk[] = [
      {
        chunk_id: "chunk_000",
        chunk_index: 0,
        chapter_index: 0,
        chapter_title: "Preface",
        is_chapter_start: true,
        block_start: 0,
        block_end: 0,
        block_indices: [0],
        raw_words: 10,
        spoken_words: 10,
        est_duration_sec: 4,
        est_audio_tokens: 100,
        text: "Intro.",
      },
      {
        chunk_id: "chunk_001",
        chunk_index: 1,
        chapter_index: 1,
        chapter_title: "Introduction",
        is_chapter_start: true,
        block_start: 1,
        block_end: 1,
        block_indices: [1],
        raw_words: 10,
        spoken_words: 10,
        est_duration_sec: 4,
        est_audio_tokens: 100,
        text: "Chapter 1 part 1.",
      },
      {
        chunk_id: "chunk_002",
        chunk_index: 2,
        chapter_index: 1,
        chapter_title: "Introduction",
        is_chapter_start: false,
        block_start: 2,
        block_end: 2,
        block_indices: [2],
        raw_words: 10,
        spoken_words: 10,
        est_duration_sec: 4,
        est_audio_tokens: 100,
        text: "Chapter 1 part 2.",
      },
    ];

    const stitched = stitchMasterWav(chunks, [w0, w1, w2]);
    expect(stitched.expectedChapters).toBe(2);
    expect(stitched.totalMs).toBe(1000 + 1200 + 1000 + 450 + 1000);
    expect(stitched.chaptersMeta).toEqual([
      { title: "Overview", startMs: 0, endMs: 1000 },
      { title: "1. Introduction", startMs: 2200, endMs: 4650 },
    ]);
    const master = parseWav(stitched.masterWavBytes);
    expect(master.numFrames).toBe(Math.round((4650 * SAMPLE_RATE) / 1000));
  });

  test("buildMasterAndEncode invokes ffmpeg and verifies ffprobe output", () => {
    const dir = makeTempDir("tts-encode-");
    const w0 = path.join(dir, "c0.wav");
    fs.writeFileSync(w0, makeSilentWav(2.0));
    const chunks: TtsChunk[] = [
      {
        chunk_id: "chunk_000",
        chunk_index: 0,
        chapter_index: 0,
        chapter_title: "Single",
        is_chapter_start: true,
        block_start: 0,
        block_end: 0,
        block_indices: [0],
        raw_words: 5,
        spoken_words: 5,
        est_duration_sec: 2,
        est_audio_tokens: 50,
        text: "Single chapter.",
      },
    ];

    const cmds: Array<{ cmd: string; args: string[] }> = [];
    const { outM4b, outMp3 } = buildMasterAndEncode({
      chunks,
      chunkWavs: [w0],
      cacheDir: path.join(dir, "cache"),
      outputDir: path.join(dir, "out"),
      outputBasename: "ch1=test",
      runCommand: (cmd, args) => {
        cmds.push({ cmd, args });
        if (cmd === "ffprobe") {
          return JSON.stringify({ chapters: [{}], format: { duration: "2.0" } });
        }
        return "";
      },
    });

    expect(outM4b).toBe(path.join(dir, "out", "ch1=test.m4b"));
    expect(outMp3).toBe(path.join(dir, "out", "ch1=test.mp3"));
    expect(cmds.map((c) => c.cmd)).toEqual(["ffmpeg", "ffmpeg", "ffprobe", "ffprobe"]);
    const ffmeta = fs.readFileSync(path.join(dir, "cache", "chapters.ffmeta"), "utf-8");
    expect(ffmeta).toContain("title=ch1\\=test");
    expect(ffmeta).toContain("title=Single");

    expect(() =>
      buildMasterAndEncode({
        chunks,
        chunkWavs: [w0],
        cacheDir: path.join(dir, "cache-nan"),
        outputDir: path.join(dir, "out-nan"),
        outputBasename: "ch1",
        runCommand: (cmd) => {
          if (cmd === "ffprobe") {
            return JSON.stringify({ chapters: [{}], format: { duration: "N/A" } });
          }
          return "";
        },
      }),
    ).toThrow("differs from master");
  });
});

describe("Mocked Gemini TTS synthesis", () => {
  const baseChunk: TtsChunk = {
    chunk_id: "chunk_000",
    chunk_index: 0,
    chapter_index: 1,
    chapter_title: "Ch1",
    is_chapter_start: true,
    block_start: 0,
    block_end: 0,
    block_indices: [0],
    raw_words: 10,
    spoken_words: 10,
    est_duration_sec: 4,
    est_audio_tokens: 100,
    text: "Sample spoken text for testing.",
  };

  test("sends flex service_tier, speech_metadata style, retries 429, and writes WAV", async () => {
    const dir = makeTempDir("tts-synth-");
    const outWav = path.join(dir, "chunk_000.wav");
    const wavB64 = Buffer.from(makeSilentWav(4.0)).toString("base64");
    const requests: Array<{ req: TtsInteractionRequest; opts?: { timeout_ms?: number } }> = [];
    const sleeps: number[] = [];
    let calls = 0;

    const client: TtsGenAIClient = {
      interactions: {
        create: async (req, opts) => {
          calls += 1;
          requests.push({ req, opts });
          if (calls === 1) {
            throw new Error("429 too many requests, retry in 3s");
          }
          return { output_audio: { data: wavB64, mime_type: "audio/wav" } };
        },
      },
    };

    const stats = await synthesizeChunkWithRetries({
      client,
      model: "gemini-3.8-flash-tts",
      voiceId: "en-gb-training-2",
      style: "calm narrator",
      serviceTier: "flex",
      chunk: baseChunk,
      outWav,
      maxRetries: 2,
      wpmMin: 95,
      wpmMax: 215,
      wpmRetries: 1,
      strictWpm: true,
      timeoutSec: 120,
      sleepFn: async (s) => {
        sleeps.push(s);
      },
    });

    expect(stats.wpm).toBeCloseTo(150, 5);
    expect(fs.existsSync(outWav)).toBe(true);
    expect(sleeps).toEqual([5]);
    expect(requests[0]?.opts).toEqual({ timeout_ms: 120_000 });
    expect(requests[0]?.req.service_tier).toBe("flex");
    expect(requests[0]?.req.input[0]?.content[0]?.annotations).toEqual([
      { type: "speech_metadata", style: "calm narrator" },
    ]);
  });

  test("omits service_tier for standard and flags WPM when strictWpm is false", async () => {
    const dir = makeTempDir("tts-wpm-");
    const outWav = path.join(dir, "chunk_000.wav");
    // 10 words in 1.0s => 600 WPM (out of range)
    const fastWav = makeSilentWav(1.0);
    const seenTiers: Array<string | undefined> = [];

    const client: TtsGenAIClient = {
      interactions: {
        create: async (req) => {
          seenTiers.push(req.service_tier);
          return { output_audio: { data: fastWav, mime_type: "audio/wav" } };
        },
      },
    };

    const stats = await synthesizeChunkWithRetries({
      client,
      model: "gemini-3.8-flash-tts",
      voiceId: "en-gb-training-2",
      style: "",
      serviceTier: "standard",
      chunk: baseChunk,
      outWav,
      maxRetries: 0,
      wpmMin: 95,
      wpmMax: 215,
      wpmRetries: 1,
      strictWpm: false,
      sleepFn: async () => {},
    });

    expect(seenTiers).toEqual([undefined, undefined]);
    expect(stats.wpm_flagged).toBe(true);
    expect(fs.existsSync(outWav)).toBe(true);

    await expect(
      synthesizeChunkWithRetries({
        client,
        model: "gemini-3.8-flash-tts",
        voiceId: "en-gb-training-2",
        style: "",
        serviceTier: "standard",
        chunk: baseChunk,
        outWav: path.join(dir, "strict.wav"),
        maxRetries: 0,
        wpmMin: 95,
        wpmMax: 215,
        wpmRetries: 0,
        strictWpm: true,
        sleepFn: async () => {},
      }),
    ).rejects.toThrow("WPM=600.0 outside");
  });

  test("rejects daily quota immediately without retrying", async () => {
    const dir = makeTempDir("tts-daily-");
    let calls = 0;
    const client: TtsGenAIClient = {
      interactions: {
        create: async () => {
          calls += 1;
          throw new Error("Free tier per day quota exhausted");
        },
      },
    };
    await expect(
      synthesizeChunkWithRetries({
        client,
        model: "gemini-3.8-flash-tts",
        voiceId: "en-gb-training-2",
        style: "",
        serviceTier: "flex",
        chunk: baseChunk,
        outWav: path.join(dir, "out.wav"),
        maxRetries: 3,
        wpmMin: 95,
        wpmMax: 215,
        wpmRetries: 0,
        strictWpm: true,
        sleepFn: async () => {},
      }),
    ).rejects.toThrow("daily quota limit");
    expect(calls).toBe(1);
  });

  test("retries corrupt WAV payload caught by inspectWav and cleans up temp files", async () => {
    const dir = makeTempDir("tts-corrupt-wav-");
    const outWav = path.join(dir, "chunk_000.wav");
    // Valid RIFF header prefix, but truncated body causes inspectWav to throw
    const badWav = new Uint8Array([0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0]);
    const goodWav = makeSilentWav(4.0);
    let calls = 0;

    const client: TtsGenAIClient = {
      interactions: {
        create: async () => {
          calls += 1;
          return { output_audio: { data: calls === 1 ? badWav : goodWav, mime_type: "audio/wav" } };
        },
      },
    };

    const stats = await synthesizeChunkWithRetries({
      client,
      model: "gemini-3.8-flash-tts",
      voiceId: "en-gb-training-2",
      style: "",
      serviceTier: "flex",
      chunk: baseChunk,
      outWav,
      maxRetries: 2,
      wpmMin: 95,
      wpmMax: 215,
      wpmRetries: 0,
      strictWpm: true,
      sleepFn: async () => {},
    });
    expect(calls).toBe(2);
    expect(stats.wpm).toBeCloseTo(150, 5);
    expect(fs.readdirSync(dir)).toEqual(["chunk_000.wav"]);
  });

  test("fails fast on permanent 4xx errors without retrying", async () => {
    const dir = makeTempDir("tts-perm-");
    expect(isPermanentApiError({ status: 404 })).toBe(true);
    expect(isPermanentApiError(new Error("400 Bad Request"))).toBe(true);
    expect(isPermanentApiError(new Error("429 Too Many Requests"))).toBe(false);

    let calls = 0;
    const client: TtsGenAIClient = {
      interactions: {
        create: async () => {
          calls += 1;
          const err = new Error("Forbidden") as Error & { status: number };
          err.status = 403;
          throw err;
        },
      },
    };

    await expect(
      synthesizeChunkWithRetries({
        client,
        model: "gemini-3.8-flash-tts",
        voiceId: "en-gb-training-2",
        style: "",
        serviceTier: "flex",
        chunk: baseChunk,
        outWav: path.join(dir, "out.wav"),
        maxRetries: 3,
        wpmMin: 95,
        wpmMax: 215,
        wpmRetries: 0,
        strictWpm: true,
        sleepFn: async () => {},
      }),
    ).rejects.toThrow("permanent API error");
    expect(calls).toBe(1);
    expect(fs.readdirSync(dir)).toEqual([]);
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
      const client = createGenAIClient("test-key", 5);
      await expect(
        client.interactions.create(
          {
            model: "gemini-3.8-flash-tts",
            input: [{ type: "user_input", content: [{ type: "text", text: "Hello" }] }],
            response_format: {
              type: "audio",
              mime_type: "audio/wav",
              sample_rate: SAMPLE_RATE,
            },
            generation_config: { speech_config: [{ voice: "en-gb-training-2" }] },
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
});

describe("CLI parsing and dry-run", () => {
  test("preserves BooleanOptionalAction last-flag-wins semantics and validates service-tier", () => {
    const defaults = parseCliArgs([]);
    expect(defaults.fixSourceTypos).toBe(true);
    expect(defaults.strictWpm).toBe(true);
    expect(defaults.serviceTier).toBe("flex");

    const toggled = parseCliArgs([
      "--no-fix-source-typos",
      "--fix-source-typos",
      "--no-strict-wpm",
      "--service-tier",
      "standard",
      "--dry-run",
    ]);
    expect(toggled.fixSourceTypos).toBe(true);
    expect(toggled.strictWpm).toBe(false);
    expect(toggled.serviceTier).toBe("standard");
    expect(toggled.dryRun).toBe(true);

    expect(() => parseCliArgs(["--service-tier", "turbo"])).toThrow("Invalid --service-tier");
    expect(() => parseCliArgs(["--delay=-1"])).toThrow("--delay must be >= 0");
    expect(() => parseCliArgs(["--timeout", "0"])).toThrow("--timeout must be > 0");
    expect(() => parseCliArgs(["--max-retries=-1"])).toThrow("--max-retries must be >= 0");
    expect(() => parseCliArgs(["--wpm-min", "0"])).toThrow("--wpm-min must be > 0");
    expect(() => parseCliArgs(["--wpm-min", "180", "--wpm-max", "180"])).toThrow(
      "--wpm-max (180) must be > --wpm-min (180)",
    );
    expect(() => parseCliArgs(["--wpm-retries=-1"])).toThrow("--wpm-retries must be >= 0");
  });

  test("main --dry-run does not write chunks JSON and does not require an API key", async () => {
    const dir = makeTempDir("tts-dryrun-");
    const blocksPath = path.join(dir, "blocks.json");
    const chunksPath = path.join(dir, "chunks.json");
    fs.writeFileSync(blocksPath, JSON.stringify(makeSampleBlocks(3, 50, 1)));

    const logs: string[] = [];
    const origLog = console.log;
    console.log = (...args: unknown[]) => {
      logs.push(args.join(" "));
    };
    try {
      await main(["--blocks-json", blocksPath, "--chunks-json", chunksPath, "--dry-run"]);
    } finally {
      console.log = origLog;
    }

    expect(fs.existsSync(chunksPath)).toBe(false);
    expect(logs.join("\n")).toContain("DRY RUN: model=gemini-3.8-flash-tts service_tier=flex");
  });
});
