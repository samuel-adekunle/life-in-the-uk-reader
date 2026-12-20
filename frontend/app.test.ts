import { describe, expect, it } from "bun:test";
import {
  binarySearchSpan,
  clampFontSize,
  findBlockIndexAtTime,
  findWordTimeAtOffset,
  formatTime,
  resolveAllowedSpeed,
  resolveHighlightTarget,
  type ReaderBlock,
} from "./app";

const SAMPLE_BLOCKS: readonly ReaderBlock[] = [
  {
    index: 0,
    chapterIndex: 0,
    tag: "h1",
    text: "Chapter 1: Values",
    start: 0,
    end: 3.0,
    sentences: [[0, 3.0, 0, 17]],
    words: [
      [0, 0.8, 0, 7],
      [0.9, 1.5, 8, 10],
      [1.6, 3.0, 11, 17],
    ],
  },
  {
    index: 1,
    chapterIndex: 1,
    tag: "p",
    text: "First sentence. Second sentence.",
    start: 4.0,
    end: 10.0,
    sentences: [
      [4.0, 6.5, 0, 15],
      [6.8, 10.0, 16, 32],
    ],
    words: [
      [4.0, 5.0, 0, 5],
      [5.1, 6.5, 6, 15],
      [6.8, 8.0, 16, 22],
      [8.2, 10.0, 23, 32],
    ],
  },
];

describe("formatTime", () => {
  it("formats seconds as zero-padded MM:SS", () => {
    expect(formatTime(0)).toBe("00:00");
    expect(formatTime(59.9)).toBe("00:59");
    expect(formatTime(65)).toBe("01:05");
    expect(formatTime(3601)).toBe("60:01");
  });

  it("clamps negative or NaN values to 00:00", () => {
    expect(formatTime(-12)).toBe("00:00");
    expect(formatTime(Number.NaN)).toBe("00:00");
  });
});

describe("clampFontSize", () => {
  it("clamps values into [14, 28] and defaults invalid numbers to 18", () => {
    expect(clampFontSize(10)).toBe(14);
    expect(clampFontSize(20)).toBe(20);
    expect(clampFontSize(40)).toBe(28);
    expect(clampFontSize(Number.NaN)).toBe(18);
  });
});

describe("resolveAllowedSpeed", () => {
  const allowed = ["0.75", "1", "1.25", "1.5", "1.75", "2"];

  it("accepts matching option values and numeric equivalents", () => {
    expect(resolveAllowedSpeed("1.5", allowed)).toBe("1.5");
    expect(resolveAllowedSpeed("1.0", allowed)).toBe("1");
    expect(resolveAllowedSpeed(" 2.0 ", allowed)).toBe("2");
  });

  it("defaults corrupted or unsupported values to 1", () => {
    expect(resolveAllowedSpeed(null, allowed)).toBe("1");
    expect(resolveAllowedSpeed("", allowed)).toBe("1");
    expect(resolveAllowedSpeed("   ", allowed)).toBe("1");
    expect(resolveAllowedSpeed("NaN", allowed)).toBe("1");
    expect(resolveAllowedSpeed("Infinity", allowed)).toBe("1");
    expect(resolveAllowedSpeed("0", allowed)).toBe("1");
    expect(resolveAllowedSpeed("3.5", allowed)).toBe("1");
    expect(resolveAllowedSpeed("fast", allowed)).toBe("1");
  });
});

describe("binarySearchSpan", () => {
  it("matches tuple spans with 20ms boundary tolerance", () => {
    const words = SAMPLE_BLOCKS[1]!.words;
    expect(binarySearchSpan(words, 4.5)).toBe(0);
    expect(binarySearchSpan(words, 3.985)).toBe(0);
    expect(binarySearchSpan(words, 6.65)).toBe(-1);
    expect(binarySearchSpan(words, 10.015)).toBe(3);
    expect(binarySearchSpan(words, 10.5)).toBe(-1);
  });

  it("matches object spans and handles empty lists", () => {
    expect(
      binarySearchSpan(
        [
          { start: 1, end: 2 },
          { start: 3, end: 4 },
        ],
        3.5,
      ),
    ).toBe(1);
    expect(binarySearchSpan([], 1)).toBe(-1);
  });
});

describe("findBlockIndexAtTime", () => {
  it("locates active blocks with 40ms boundary tolerance", () => {
    expect(findBlockIndexAtTime(SAMPLE_BLOCKS, -0.03)).toBe(0);
    expect(findBlockIndexAtTime(SAMPLE_BLOCKS, 2.5)).toBe(0);
    expect(findBlockIndexAtTime(SAMPLE_BLOCKS, 3.5)).toBe(-1);
    expect(findBlockIndexAtTime(SAMPLE_BLOCKS, 4.0)).toBe(1);
    expect(findBlockIndexAtTime(SAMPLE_BLOCKS, 10.03)).toBe(1);
    expect(findBlockIndexAtTime(SAMPLE_BLOCKS, 12.0)).toBe(-1);
  });
});

describe("resolveHighlightTarget", () => {
  it("returns block, sentence, word, and chapter keys for active time", () => {
    expect(resolveHighlightTarget(SAMPLE_BLOCKS, 7.2)).toEqual({
      blockIndex: 1,
      sentenceIndex: 1,
      wordIndex: 2,
      chapterIndex: 1,
      key: "1:1:2",
      sentenceKey: "1:1",
    });
  });

  it("handles gaps between blocks and gaps between words inside a block", () => {
    expect(resolveHighlightTarget(SAMPLE_BLOCKS, 3.5)).toBeNull();
    expect(resolveHighlightTarget(SAMPLE_BLOCKS, 6.65)).toEqual({
      blockIndex: 1,
      sentenceIndex: -1,
      wordIndex: -1,
      chapterIndex: 1,
      key: "1:-1:-1",
      sentenceKey: "1:-1",
    });
  });
});

describe("findWordTimeAtOffset", () => {
  it("returns exact matching word start time", () => {
    const words = SAMPLE_BLOCKS[1]!.words;
    expect(findWordTimeAtOffset(words, 0)).toBe(4.0);
    expect(findWordTimeAtOffset(words, 18)).toBe(6.8);
    expect(findWordTimeAtOffset(words, 32)).toBe(8.2);
  });

  it("picks the nearest word when offset falls in whitespace between words", () => {
    const words = SAMPLE_BLOCKS[0]!.words;
    expect(findWordTimeAtOffset(words, 10)).toBe(0.9);
    expect(findWordTimeAtOffset(words, 99)).toBe(1.6);
  });

  it("returns null for negative offset or empty word list", () => {
    expect(findWordTimeAtOffset(SAMPLE_BLOCKS[0]!.words, -1)).toBeNull();
    expect(findWordTimeAtOffset([], 0)).toBeNull();
  });
});
