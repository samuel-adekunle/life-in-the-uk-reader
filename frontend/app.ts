export interface ChapterManifestEntry {
  readonly id: string;
  readonly title: string;
  readonly dataUrl: string;
  readonly audioUrl: string;
  readonly m4bUrl?: string;
  readonly m4bFilename?: string;
}

/** Tuple of [startSec, endSec, charStart, charEnd]. */
export type AlignmentSpan = readonly [number, number, number, number];

export interface SpanObject {
  readonly start: number;
  readonly end: number;
}

export type TimeSpan = AlignmentSpan | SpanObject;

export type BlockTag = "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "p" | "li";

export interface ChapterSection {
  readonly index: number;
  readonly title: string;
  readonly start: number;
  readonly end: number;
  readonly blockIndex: number;
}

export interface ReaderBlock {
  readonly index: number;
  readonly chapterIndex: number;
  readonly tag: BlockTag;
  readonly text: string;
  readonly start: number;
  readonly end: number;
  readonly sentences: readonly AlignmentSpan[];
  readonly words: readonly AlignmentSpan[];
}

export interface ChapterDocument {
  readonly id: string;
  readonly title: string;
  readonly audioUrl: string;
  readonly duration: number;
  readonly chapters: readonly ChapterSection[];
  readonly blocks: readonly ReaderBlock[];
}

export interface HighlightTarget {
  readonly blockIndex: number;
  readonly sentenceIndex: number;
  readonly wordIndex: number;
  readonly chapterIndex: number;
  readonly key: string;
  readonly sentenceKey: string;
}

interface ReaderElements {
  readonly metaColorScheme: HTMLMetaElement;
  readonly chapterSelect: HTMLSelectElement;
  readonly sectionSelect: HTMLSelectElement;
  readonly fontDec: HTMLButtonElement;
  readonly fontInc: HTMLButtonElement;
  readonly followToggle: HTMLButtonElement;
  readonly downloadM4b: HTMLAnchorElement | null;
  readonly themeToggle: HTMLButtonElement;
  readonly article: HTMLElement;
  readonly resumeFollowBtn: HTMLButtonElement;
  readonly playBtn: HTMLButtonElement;
  readonly backBtn: HTMLButtonElement;
  readonly fwdBtn: HTMLButtonElement;
  readonly seekSlider: HTMLInputElement;
  readonly timeCurrent: HTMLElement;
  readonly timeRemaining: HTMLElement;
  readonly speedSelect: HTMLSelectElement;
  readonly audio: HTMLAudioElement;
}

interface ReaderState {
  chapters: ChapterManifestEntry[];
  doc: ChapterDocument | null;
  blockEls: HTMLElement[];
  blockTextNodes: (ChildNode | null)[];
  followEnabled: boolean;
  isScrubbing: boolean;
  rafId: number | null;
  lastActiveKey: string;
  lastChapterIdx: number;
  lastSaveMs: number;
  lastAutoScrollMs: number;
  fallbackActiveBlockEl: HTMLElement | null;
  fallbackOrigText: string;
  loadSeq: number;
  loadAbort: AbortController | null;
  loadedMetaCleanup: (() => void) | null;
}

const STORAGE_COLOR_SCHEME = "color-scheme";
const STORAGE_FONT_PX = "reader:fontPx";
const STORAGE_SPEED = "reader:speed";
const STORAGE_LAST_CHAPTER = "reader:lastChapter";

const MIN_FONT_PX = 14;
const MAX_FONT_PX = 28;
const DEFAULT_FONT_PX = 18;
const SPAN_EPSILON_SEC = 0.02;
const BLOCK_EPSILON_SEC = 0.04;

export function formatTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

export function clampFontSize(px: number): number {
  if (!Number.isFinite(px)) return DEFAULT_FONT_PX;
  return Math.max(MIN_FONT_PX, Math.min(MAX_FONT_PX, px));
}

export function resolveAllowedSpeed(
  raw: string | null,
  allowedValues: readonly string[],
): string {
  if (raw === null) return "1";
  const trimmed = raw.trim();
  if (!trimmed) return "1";
  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed)) return "1";
  const matched = allowedValues.find((value) => {
    const candidate = Number(value);
    return Number.isFinite(candidate) && candidate === parsed;
  });
  return matched ?? "1";
}

export function binarySearchSpan(items: readonly TimeSpan[], t: number): number {
  let lo = 0;
  let hi = items.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const item = items[mid];
    if (!item) return -1;
    const start = Array.isArray(item) ? item[0] : (item as SpanObject).start;
    const end = Array.isArray(item) ? item[1] : (item as SpanObject).end;
    if (t < start - SPAN_EPSILON_SEC) {
      hi = mid - 1;
    } else if (t > end + SPAN_EPSILON_SEC) {
      lo = mid + 1;
    } else {
      return mid;
    }
  }
  return -1;
}

export function findBlockIndexAtTime(
  blocks: readonly Pick<ReaderBlock, "start" | "end">[],
  t: number,
): number {
  let lo = 0;
  let hi = blocks.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const b = blocks[mid];
    if (!b) return -1;
    if (t < b.start - BLOCK_EPSILON_SEC) {
      hi = mid - 1;
    } else if (t > b.end + BLOCK_EPSILON_SEC) {
      lo = mid + 1;
    } else {
      return mid;
    }
  }
  return -1;
}

export function resolveHighlightTarget(
  blocks: readonly ReaderBlock[],
  t: number,
): HighlightTarget | null {
  const blockIndex = findBlockIndexAtTime(blocks, t);
  if (blockIndex === -1) return null;
  const blk = blocks[blockIndex];
  if (!blk) return null;
  const sentenceIndex = binarySearchSpan(blk.sentences, t);
  const wordIndex = binarySearchSpan(blk.words, t);
  const sentenceKey = `${blockIndex}:${sentenceIndex}`;
  return {
    blockIndex,
    sentenceIndex,
    wordIndex,
    chapterIndex: blk.chapterIndex,
    key: `${sentenceKey}:${wordIndex}`,
    sentenceKey,
  };
}

export function findWordTimeAtOffset(
  words: readonly AlignmentSpan[],
  offset: number,
): number | null {
  const first = words[0];
  if (offset < 0 || !first) return null;
  let bestWord: AlignmentSpan = first;
  let bestDist = Infinity;
  for (const w of words) {
    const [, , c0, c1] = w;
    if (offset >= c0 && offset <= c1) {
      return w[0];
    }
    const dist = offset < c0 ? c0 - offset : offset - c1;
    if (dist < bestDist) {
      bestDist = dist;
      bestWord = w;
    }
  }
  return bestWord[0];
}

function supportsCssHighlights(): boolean {
  return typeof CSS !== "undefined" && "highlights" in CSS && typeof Highlight !== "undefined";
}

function safeGetStorage(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeSetStorage(key: string, val: string | null): void {
  try {
    if (val === null) {
      localStorage.removeItem(key);
    } else {
      localStorage.setItem(key, val);
    }
  } catch {}
}

function requireElement<T extends HTMLElement>(id: string, ctor: abstract new () => T): T {
  const node = document.getElementById(id);
  if (!(node instanceof ctor)) {
    throw new Error(`Missing required element #${id}`);
  }
  return node;
}

function getElements(): ReaderElements {
  const metaColorScheme = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
  if (!metaColorScheme) {
    throw new Error('Missing meta[name="color-scheme"]');
  }
  const downloadNode = document.getElementById("download-m4b");
  return {
    metaColorScheme,
    chapterSelect: requireElement("chapter-select", HTMLSelectElement),
    sectionSelect: requireElement("section-select", HTMLSelectElement),
    fontDec: requireElement("font-dec", HTMLButtonElement),
    fontInc: requireElement("font-inc", HTMLButtonElement),
    followToggle: requireElement("follow-toggle", HTMLButtonElement),
    downloadM4b: downloadNode instanceof HTMLAnchorElement ? downloadNode : null,
    themeToggle: requireElement("theme-toggle", HTMLButtonElement),
    article: requireElement("reader-article", HTMLElement),
    resumeFollowBtn: requireElement("resume-follow-btn", HTMLButtonElement),
    playBtn: requireElement("play-btn", HTMLButtonElement),
    backBtn: requireElement("back-btn", HTMLButtonElement),
    fwdBtn: requireElement("fwd-btn", HTMLButtonElement),
    seekSlider: requireElement("seek-slider", HTMLInputElement),
    timeCurrent: requireElement("time-current", HTMLElement),
    timeRemaining: requireElement("time-remaining", HTMLElement),
    speedSelect: requireElement("speed-select", HTMLSelectElement),
    audio: requireElement("audio-player", HTMLAudioElement),
  };
}

function getClickOffsetInBlock(textNode: Node, clientX: number, clientY: number): number {
  if (typeof document.caretPositionFromPoint === "function") {
    const pos = document.caretPositionFromPoint(clientX, clientY);
    if (pos && pos.offsetNode === textNode) return pos.offset;
  } else if (typeof document.caretRangeFromPoint === "function") {
    const range = document.caretRangeFromPoint(clientX, clientY);
    if (range && range.startContainer === textNode) return range.startOffset;
  }
  return -1;
}

export async function init(): Promise<void> {
  const el = getElements();
  const hasHighlights = supportsCssHighlights();

  const state: ReaderState = {
    chapters: [],
    doc: null,
    blockEls: [],
    blockTextNodes: [],
    followEnabled: true,
    isScrubbing: false,
    rafId: null,
    lastActiveKey: "",
    lastChapterIdx: -1,
    lastSaveMs: 0,
    lastAutoScrollMs: 0,
    fallbackActiveBlockEl: null,
    fallbackOrigText: "",
    loadSeq: 0,
    loadAbort: null,
    loadedMetaCleanup: null,
  };

  function getSystemScheme(): "light" | "dark" {
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function getRenderedScheme(): "light" | "dark" {
    const stored = safeGetStorage(STORAGE_COLOR_SCHEME);
    if (stored === "light" || stored === "dark") return stored;
    return getSystemScheme();
  }

  function applyThemeFromStorage(): void {
    const stored = safeGetStorage(STORAGE_COLOR_SCHEME);
    el.metaColorScheme.content = stored === "light" || stored === "dark" ? stored : "light dark";
  }

  function toggleTheme(): void {
    const target = getRenderedScheme() === "dark" ? "light" : "dark";
    if (target !== getSystemScheme()) {
      safeSetStorage(STORAGE_COLOR_SCHEME, target);
    } else {
      safeSetStorage(STORAGE_COLOR_SCHEME, null);
    }
    applyThemeFromStorage();
  }

  function applyFontSize(px: number): number {
    const clamped = clampFontSize(px);
    document.documentElement.style.setProperty("--reader-font-size", `${clamped}px`);
    safeSetStorage(STORAGE_FONT_PX, String(clamped));
    return clamped;
  }

  function syncSeekSliderUI(currentSec: number, durationSec: number): void {
    const dur = Math.max(1, durationSec || 100);
    const cur = Math.max(0, Math.min(dur, currentSec || 0));
    el.seekSlider.min = "0";
    el.seekSlider.max = String(dur);
    el.seekSlider.value = String(cur);
    el.seekSlider.style.setProperty("--attr-min", "0");
    el.seekSlider.style.setProperty("--attr-max", String(dur));
    el.seekSlider.style.setProperty("--control-value", String(cur));
    el.seekSlider.setAttribute("aria-valuetext", `${formatTime(cur)} of ${formatTime(dur)}`);
    el.timeCurrent.textContent = formatTime(cur);
    el.timeRemaining.textContent = `-${formatTime(Math.max(0, dur - cur))}`;
  }

  function setFollowEnabled(enabled: boolean): void {
    state.followEnabled = enabled;
    el.followToggle.setAttribute("aria-pressed", enabled ? "true" : "false");
    el.resumeFollowBtn.hidden = enabled;
  }

  function clearFallbackHighlight(): void {
    if (state.fallbackActiveBlockEl) {
      state.fallbackActiveBlockEl.classList.remove("block-active");
      state.fallbackActiveBlockEl.textContent = state.fallbackOrigText;
      state.fallbackActiveBlockEl = null;
      state.fallbackOrigText = "";
    }
  }

  function clearAllHighlights(): void {
    if (hasHighlights) {
      CSS.highlights.clear();
    } else {
      clearFallbackHighlight();
    }
  }

  function maybeAutoScroll(targetRect: DOMRect | null): void {
    if (!state.followEnabled || !targetRect) return;
    const topBound = 78;
    const bottomBound = window.innerHeight - 96;
    if (targetRect.top >= topBound && targetRect.bottom <= bottomBound) return;

    const targetY = window.scrollY + targetRect.top - window.innerHeight * 0.34;
    state.lastAutoScrollMs = performance.now();
    window.scrollTo({ top: Math.max(0, targetY), behavior: "smooth" });
  }

  function applyActiveHighlight(t: number): void {
    if (!state.doc) return;
    const target = resolveHighlightTarget(state.doc.blocks, t);

    if (!target) {
      if (state.lastActiveKey !== "none") {
        clearAllHighlights();
        state.lastActiveKey = "none";
      }
      return;
    }

    if (target.key === state.lastActiveKey) return;
    const prevSentKey = state.lastActiveKey.split(":").slice(0, 2).join(":");
    const sentenceChanged = prevSentKey !== target.sentenceKey;
    state.lastActiveKey = target.key;

    if (target.chapterIndex !== state.lastChapterIdx) {
      state.lastChapterIdx = target.chapterIndex;
      el.sectionSelect.value = String(target.chapterIndex);
    }

    const blk = state.doc.blocks[target.blockIndex];
    const textNode = state.blockTextNodes[target.blockIndex];
    const blockEl = state.blockEls[target.blockIndex];
    if (!blk || !textNode || !blockEl) return;

    if (hasHighlights) {
      CSS.highlights.clear();
      let sentRect: DOMRect | null = null;
      const textLen = textNode.textContent?.length ?? 0;

      const sentence = target.sentenceIndex !== -1 ? blk.sentences[target.sentenceIndex] : undefined;
      if (sentence) {
        const [, , c0, c1] = sentence;
        const sRange = new Range();
        sRange.setStart(textNode, Math.max(0, c0));
        sRange.setEnd(textNode, Math.min(textLen, c1));
        const sentHi = new Highlight(sRange);
        sentHi.priority = 0;
        CSS.highlights.set("active-sentence", sentHi);
        sentRect = sRange.getBoundingClientRect();
      }

      const word = target.wordIndex !== -1 ? blk.words[target.wordIndex] : undefined;
      if (word) {
        const [, , w0, w1] = word;
        const wRange = new Range();
        wRange.setStart(textNode, Math.max(0, w0));
        wRange.setEnd(textNode, Math.min(textLen, w1));
        const wordHi = new Highlight(wRange);
        wordHi.priority = 1;
        CSS.highlights.set("active-word", wordHi);
        if (!sentRect) sentRect = wRange.getBoundingClientRect();
      }

      if (sentenceChanged) {
        maybeAutoScroll(sentRect ?? blockEl.getBoundingClientRect());
      }
    } else if (sentenceChanged || state.fallbackActiveBlockEl !== blockEl) {
      clearFallbackHighlight();
      state.fallbackActiveBlockEl = blockEl;
      state.fallbackOrigText = blk.text;
      blockEl.classList.add("block-active");
      const sentence = target.sentenceIndex !== -1 ? blk.sentences[target.sentenceIndex] : undefined;
      if (sentence) {
        const [, , c0, c1] = sentence;
        const frag = document.createDocumentFragment();
        frag.append(blk.text.slice(0, c0));
        const mark = document.createElement("mark");
        mark.className = "fallback-active";
        mark.textContent = blk.text.slice(c0, c1);
        frag.append(mark);
        frag.append(blk.text.slice(c1));
        blockEl.replaceChildren(frag);
        maybeAutoScroll(mark.getBoundingClientRect());
      } else {
        maybeAutoScroll(blockEl.getBoundingClientRect());
      }
    }
  }

  function savePlaybackTime(sec: number, force = false): void {
    if (!state.doc) return;
    const now = performance.now();
    if (!force && now - state.lastSaveMs < 1000) return;
    state.lastSaveMs = now;
    safeSetStorage(`reader:${state.doc.id}:time`, sec.toFixed(2));
  }

  function seekTo(seconds: number, autoPlay = false): void {
    const dur = el.audio.duration || state.doc?.duration || 0;
    const clamped = Math.max(0, Math.min(dur || seconds, seconds));
    el.audio.currentTime = clamped;
    syncSeekSliderUI(clamped, dur);
    applyActiveHighlight(clamped);
    savePlaybackTime(clamped, true);
    if (autoPlay && el.audio.paused) {
      void el.audio.play().catch(() => {});
    }
  }

  function handleArticleClick(event: MouseEvent): void {
    if (!state.doc || !(event.target instanceof Element)) return;
    const blockEl = event.target.closest<HTMLElement>("[data-block-index]");
    if (!blockEl) return;

    const bIdx = Number(blockEl.dataset.blockIndex);
    const blk = state.doc.blocks[bIdx];
    if (!blk) return;

    const textNode = state.blockTextNodes[bIdx];
    let targetTime = blk.start;

    if (textNode && blockEl.firstChild === textNode) {
      const offset = getClickOffsetInBlock(textNode, event.clientX, event.clientY);
      const wordTime = findWordTimeAtOffset(blk.words, offset);
      if (wordTime !== null) {
        targetTime = wordTime;
      }
    }

    seekTo(targetTime, true);
  }

  function tickRaf(): void {
    if (!el.audio.paused && !el.audio.ended) {
      const t = el.audio.currentTime;
      if (!state.isScrubbing) {
        syncSeekSliderUI(t, el.audio.duration || state.doc?.duration || 0);
      }
      applyActiveHighlight(t);
      savePlaybackTime(t);
      state.rafId = requestAnimationFrame(tickRaf);
    } else {
      state.rafId = null;
    }
  }

  function startRaf(): void {
    if (state.rafId === null) {
      state.rafId = requestAnimationFrame(tickRaf);
    }
  }

  function stopRaf(): void {
    if (state.rafId !== null) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
  }

  function renderDocument(doc: ChapterDocument): void {
    state.doc = doc;
    state.blockEls = new Array<HTMLElement>(doc.blocks.length);
    state.blockTextNodes = new Array<ChildNode | null>(doc.blocks.length);
    state.lastActiveKey = "";
    state.lastChapterIdx = -1;
    clearAllHighlights();

    el.sectionSelect.replaceChildren();
    for (const ch of doc.chapters) {
      const opt = document.createElement("option");
      opt.value = String(ch.index);
      opt.textContent = `${formatTime(ch.start)}  ${ch.title}`;
      el.sectionSelect.append(opt);
    }

    const frag = document.createDocumentFragment();
    let curSectionEl: HTMLElement | null = null;
    let curSectionIdx = -1;
    let inCommonwealth = false;

    for (const blk of doc.blocks) {
      if (blk.chapterIndex !== curSectionIdx || !curSectionEl) {
        curSectionIdx = blk.chapterIndex;
        curSectionEl = document.createElement("section");
        curSectionEl.className = curSectionIdx >= 2 ? "chapter-section deferred-section" : "chapter-section";
        curSectionEl.dataset.chapterIndex = String(curSectionIdx);
        frag.append(curSectionEl);
      }

      if (blk.tag.startsWith("h")) {
        inCommonwealth = blk.tag === "h4" && blk.text === "Commonwealth members";
      }

      const domTag = blk.tag === "li" ? "p" : blk.tag;
      const nodeEl = document.createElement(domTag);
      nodeEl.className = "reader-block";
      if (blk.text.startsWith("• ")) nodeEl.classList.add("is-bullet");
      if (inCommonwealth && blk.tag === "p") nodeEl.classList.add("is-cw-item");
      nodeEl.dataset.blockIndex = String(blk.index);
      nodeEl.textContent = blk.text;

      state.blockEls[blk.index] = nodeEl;
      state.blockTextNodes[blk.index] = nodeEl.firstChild;
      curSectionEl.append(nodeEl);
    }

    el.article.replaceChildren(frag);
    document.title = doc.title;

    if ("mediaSession" in navigator) {
      navigator.mediaSession.metadata = new MediaMetadata({
        title: doc.title,
        artist: "Life in the UK Test",
      });
      navigator.mediaSession.setActionHandler("play", () => {
        void el.audio.play().catch(() => {});
      });
      navigator.mediaSession.setActionHandler("pause", () => {
        el.audio.pause();
      });
      navigator.mediaSession.setActionHandler("seekbackward", () => seekTo(el.audio.currentTime - 10));
      navigator.mediaSession.setActionHandler("seekforward", () => seekTo(el.audio.currentTime + 10));
      navigator.mediaSession.setActionHandler("seekto", (d) => {
        if (typeof d.seekTime === "number") seekTo(d.seekTime);
      });
    }
  }

  async function loadChapter(chapterId: string): Promise<void> {
    const entry = state.chapters.find((c) => c.id === chapterId) ?? state.chapters[0];
    if (!entry) return;

    const loadId = ++state.loadSeq;
    state.loadAbort?.abort();
    const controller = new AbortController();
    state.loadAbort = controller;
    state.loadedMetaCleanup?.();
    state.loadedMetaCleanup = null;

    el.audio.pause();
    stopRaf();
    el.article.textContent = "Loading chapter...";

    let doc: ChapterDocument;
    try {
      const resp = await fetch(entry.dataUrl, { signal: controller.signal });
      if (!resp.ok) throw new Error(`Failed to load ${entry.dataUrl}: ${resp.status}`);
      doc = (await resp.json()) as ChapterDocument;
    } catch (err) {
      if (controller.signal.aborted || loadId !== state.loadSeq) {
        return;
      }
      throw err;
    }

    if (loadId !== state.loadSeq || controller.signal.aborted) {
      return;
    }
    state.loadAbort = null;

    renderDocument(doc);
    el.chapterSelect.value = entry.id;
    el.audio.src = entry.audioUrl;
    if (el.downloadM4b) {
      if (entry.m4bUrl) {
        el.downloadM4b.href = entry.m4bUrl;
        el.downloadM4b.download = entry.m4bFilename ?? "";
        el.downloadM4b.hidden = false;
      } else {
        el.downloadM4b.hidden = true;
      }
    }
    safeSetStorage(STORAGE_LAST_CHAPTER, entry.id);
    const nextUrl = new URL(window.location.href);
    nextUrl.searchParams.set("chapter", entry.id);
    history.replaceState(null, "", nextUrl);

    const allowedSpeeds = Array.from(el.speedSelect.options, (opt) => opt.value);
    const speedValue = resolveAllowedSpeed(safeGetStorage(STORAGE_SPEED), allowedSpeeds);
    const speedRate = Number(speedValue);
    const safeSpeed = Number.isFinite(speedRate) && speedRate > 0 ? speedRate : 1;
    el.speedSelect.value = speedValue;
    el.audio.playbackRate = safeSpeed;

    const savedTime = Number(safeGetStorage(`reader:${doc.id}:time`) ?? "0");
    const initialTime = Number.isFinite(savedTime) && savedTime > 0 && savedTime < doc.duration ? savedTime : 0;

    syncSeekSliderUI(initialTime, doc.duration);
    const onLoadedMetadata = (): void => {
      if (loadId !== state.loadSeq) return;
      state.loadedMetaCleanup = null;
      if (initialTime > 0) el.audio.currentTime = initialTime;
      const nextRate = Number(el.speedSelect.value);
      el.audio.playbackRate = Number.isFinite(nextRate) && nextRate > 0 ? nextRate : 1;
      syncSeekSliderUI(el.audio.currentTime || initialTime, el.audio.duration || doc.duration);
      applyActiveHighlight(el.audio.currentTime || initialTime);
    };
    el.audio.addEventListener("loadedmetadata", onLoadedMetadata, { once: true });
    state.loadedMetaCleanup = () => {
      el.audio.removeEventListener("loadedmetadata", onLoadedMetadata);
    };
    applyActiveHighlight(initialTime);
  }

  function markUserScrolled(): void {
    if (!state.followEnabled || el.audio.paused) return;
    if (performance.now() - state.lastAutoScrollMs < 750) return;
    setFollowEnabled(false);
  }

  applyThemeFromStorage();
  window.addEventListener("storage", (e: StorageEvent) => {
    if (e.key === STORAGE_COLOR_SCHEME) applyThemeFromStorage();
  });

  let fontPx = clampFontSize(Number(safeGetStorage(STORAGE_FONT_PX) ?? String(DEFAULT_FONT_PX)));
  fontPx = applyFontSize(fontPx);

  el.fontDec.addEventListener("click", () => {
    fontPx = applyFontSize(fontPx - 2);
  });
  el.fontInc.addEventListener("click", () => {
    fontPx = applyFontSize(fontPx + 2);
  });
  el.themeToggle.addEventListener("click", toggleTheme);

  el.followToggle.addEventListener("click", () => {
    setFollowEnabled(!state.followEnabled);
    if (state.followEnabled) {
      state.lastActiveKey = "";
      applyActiveHighlight(el.audio.currentTime);
    }
  });
  el.resumeFollowBtn.addEventListener("click", () => {
    setFollowEnabled(true);
    state.lastActiveKey = "";
    applyActiveHighlight(el.audio.currentTime);
  });

  el.article.addEventListener("click", handleArticleClick);
  window.addEventListener("wheel", markUserScrolled, { passive: true });
  window.addEventListener("touchmove", markUserScrolled, { passive: true });

  el.playBtn.addEventListener("click", () => {
    if (el.audio.paused) {
      void el.audio.play().catch(() => {});
    } else {
      el.audio.pause();
    }
  });
  el.backBtn.addEventListener("click", () => seekTo(el.audio.currentTime - 10));
  el.fwdBtn.addEventListener("click", () => seekTo(el.audio.currentTime + 10));

  el.speedSelect.addEventListener("change", () => {
    const allowedSpeeds = Array.from(el.speedSelect.options, (opt) => opt.value);
    const speedValue = resolveAllowedSpeed(el.speedSelect.value, allowedSpeeds);
    const rate = Number(speedValue);
    el.speedSelect.value = speedValue;
    el.audio.playbackRate = Number.isFinite(rate) && rate > 0 ? rate : 1;
    safeSetStorage(STORAGE_SPEED, speedValue);
  });

  el.sectionSelect.addEventListener("change", () => {
    if (!state.doc) return;
    const chIdx = Number(el.sectionSelect.value);
    const ch = state.doc.chapters.find((c) => c.index === chIdx);
    if (!ch) return;
    setFollowEnabled(true);
    seekTo(ch.start, !el.audio.paused);
    const blkEl = state.blockEls[ch.blockIndex];
    if (blkEl) {
      state.lastAutoScrollMs = performance.now();
      blkEl.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  });

  el.chapterSelect.addEventListener("change", () => {
    void loadChapter(el.chapterSelect.value).catch((err: unknown) => {
      const msg = err instanceof Error ? err.message : String(err);
      el.article.textContent = `Error: ${msg}`;
    });
  });

  const endScrub = (): void => {
    state.isScrubbing = false;
  };
  el.seekSlider.addEventListener("pointerdown", () => {
    state.isScrubbing = true;
  });
  window.addEventListener("pointerup", endScrub);
  window.addEventListener("pointercancel", endScrub);
  el.seekSlider.addEventListener("input", () => {
    state.isScrubbing = true;
    const v = Number(el.seekSlider.value);
    syncSeekSliderUI(v, el.audio.duration || state.doc?.duration || 0);
    applyActiveHighlight(v);
  });
  el.seekSlider.addEventListener("change", () => {
    state.isScrubbing = false;
    seekTo(Number(el.seekSlider.value), !el.audio.paused);
  });

  el.audio.addEventListener("play", () => {
    el.playBtn.textContent = "Pause";
    el.playBtn.setAttribute("aria-label", "Pause");
    startRaf();
  });
  el.audio.addEventListener("pause", () => {
    el.playBtn.textContent = "Play";
    el.playBtn.setAttribute("aria-label", "Play");
    stopRaf();
    savePlaybackTime(el.audio.currentTime, true);
  });
  el.audio.addEventListener("ended", () => {
    el.playBtn.textContent = "Play";
    el.playBtn.setAttribute("aria-label", "Play");
    stopRaf();
  });
  el.audio.addEventListener("seeked", () => {
    const t = el.audio.currentTime;
    syncSeekSliderUI(t, el.audio.duration || state.doc?.duration || 0);
    applyActiveHighlight(t);
    savePlaybackTime(t, true);
  });
  el.audio.addEventListener("timeupdate", () => {
    if (!state.isScrubbing) {
      syncSeekSliderUI(el.audio.currentTime, el.audio.duration || state.doc?.duration || 0);
    }
    applyActiveHighlight(el.audio.currentTime);
  });

  window.addEventListener("keydown", (e: KeyboardEvent) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = e.target instanceof Element ? e.target.tagName : undefined;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || tag === "BUTTON") return;
    if (e.code === "Space") {
      e.preventDefault();
      el.playBtn.click();
    } else if (e.code === "ArrowLeft") {
      e.preventDefault();
      seekTo(el.audio.currentTime - 10);
    } else if (e.code === "ArrowRight") {
      e.preventDefault();
      seekTo(el.audio.currentTime + 10);
    } else if (e.key === "f" || e.key === "F") {
      e.preventDefault();
      el.followToggle.click();
    }
  });

  window.addEventListener("beforeunload", () => savePlaybackTime(el.audio.currentTime, true));

  const resp = await fetch("/data/chapters.json");
  if (!resp.ok) throw new Error(`Failed to load /data/chapters.json (${resp.status})`);
  state.chapters = (await resp.json()) as ChapterManifestEntry[];

  el.chapterSelect.replaceChildren();
  for (const ch of state.chapters) {
    const opt = document.createElement("option");
    opt.value = ch.id;
    opt.textContent = ch.title;
    el.chapterSelect.append(opt);
  }
  el.chapterSelect.disabled = state.chapters.length <= 1;

  const firstChapter = state.chapters[0];
  if (firstChapter) {
    const requested = new URLSearchParams(window.location.search).get("chapter");
    const saved = safeGetStorage(STORAGE_LAST_CHAPTER);
    const validIds = new Set(state.chapters.map((c) => c.id));
    const initialId =
      requested && validIds.has(requested)
        ? requested
        : saved && validIds.has(saved)
          ? saved
          : firstChapter.id;
    await loadChapter(initialId);
  } else {
    el.article.textContent = "No aligned chapters found.";
  }
}

if (typeof document !== "undefined" && typeof window !== "undefined") {
  void init().catch((err: unknown) => {
    const article = document.getElementById("reader-article");
    if (article) {
      const msg = err instanceof Error ? err.message : String(err);
      article.textContent = `Reader initialization failed: ${msg}`;
    }
  });
}
