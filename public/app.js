const SUPPORTS_HIGHLIGHTS =
  typeof CSS !== "undefined" && "highlights" in CSS && typeof Highlight !== "undefined";

const STORAGE_COLOR_SCHEME = "color-scheme";
const STORAGE_FONT_PX = "reader:fontPx";
const STORAGE_SPEED = "reader:speed";
const STORAGE_LAST_CHAPTER = "reader:lastChapter";

const el = {
  metaColorScheme: document.querySelector('meta[name="color-scheme"]'),
  chapterSelect: document.getElementById("chapter-select"),
  sectionSelect: document.getElementById("section-select"),
  fontDec: document.getElementById("font-dec"),
  fontInc: document.getElementById("font-inc"),
  followToggle: document.getElementById("follow-toggle"),
  downloadM4b: document.getElementById("download-m4b"),
  themeToggle: document.getElementById("theme-toggle"),
  article: document.getElementById("reader-article"),
  resumeFollowBtn: document.getElementById("resume-follow-btn"),
  playBtn: document.getElementById("play-btn"),
  backBtn: document.getElementById("back-btn"),
  fwdBtn: document.getElementById("fwd-btn"),
  seekSlider: document.getElementById("seek-slider"),
  timeCurrent: document.getElementById("time-current"),
  timeRemaining: document.getElementById("time-remaining"),
  speedSelect: document.getElementById("speed-select"),
  audio: document.getElementById("audio-player"),
};

const state = {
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
};

function safeGetStorage(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeSetStorage(key, val) {
  try {
    if (val === null) {
      localStorage.removeItem(key);
    } else {
      localStorage.setItem(key, val);
    }
  } catch {}
}

function formatTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function getSystemScheme() {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function getRenderedScheme() {
  const stored = safeGetStorage(STORAGE_COLOR_SCHEME);
  if (stored === "light" || stored === "dark") return stored;
  return getSystemScheme();
}

function applyThemeFromStorage() {
  const stored = safeGetStorage(STORAGE_COLOR_SCHEME);
  el.metaColorScheme.content = stored === "light" || stored === "dark" ? stored : "light dark";
}

function toggleTheme() {
  const target = getRenderedScheme() === "dark" ? "light" : "dark";
  if (target !== getSystemScheme()) {
    safeSetStorage(STORAGE_COLOR_SCHEME, target);
  } else {
    safeSetStorage(STORAGE_COLOR_SCHEME, null);
  }
  applyThemeFromStorage();
}

function applyFontSize(px) {
  const clamped = Math.max(14, Math.min(28, px));
  document.documentElement.style.setProperty("--reader-font-size", `${clamped}px`);
  safeSetStorage(STORAGE_FONT_PX, String(clamped));
  return clamped;
}

function syncSeekSliderUI(currentSec, durationSec) {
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

function setFollowEnabled(enabled) {
  state.followEnabled = enabled;
  el.followToggle.setAttribute("aria-pressed", enabled ? "true" : "false");
  el.resumeFollowBtn.hidden = enabled;
}

function binarySearchSpan(items, t) {
  let lo = 0;
  let hi = items.length - 1;
  let candidate = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const item = items[mid];
    const start = Array.isArray(item) ? item[0] : item.start;
    const end = Array.isArray(item) ? item[1] : item.end;
    if (t < start - 0.02) {
      hi = mid - 1;
    } else if (t > end + 0.02) {
      lo = mid + 1;
    } else {
      candidate = mid;
      break;
    }
  }
  return candidate;
}

function findBlockIndexAtTime(blocks, t) {
  let lo = 0;
  let hi = blocks.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const b = blocks[mid];
    if (t < b.start - 0.04) {
      hi = mid - 1;
    } else if (t > b.end + 0.04) {
      lo = mid + 1;
    } else {
      return mid;
    }
  }
  return -1;
}

function clearFallbackHighlight() {
  if (state.fallbackActiveBlockEl) {
    state.fallbackActiveBlockEl.classList.remove("block-active");
    state.fallbackActiveBlockEl.textContent = state.fallbackOrigText;
    state.fallbackActiveBlockEl = null;
    state.fallbackOrigText = "";
  }
}

function clearAllHighlights() {
  if (SUPPORTS_HIGHLIGHTS) {
    CSS.highlights.clear();
  } else {
    clearFallbackHighlight();
  }
}

function maybeAutoScroll(targetRect) {
  if (!state.followEnabled || !targetRect) return;
  const topBound = 78;
  const bottomBound = window.innerHeight - 96;
  if (targetRect.top >= topBound && targetRect.bottom <= bottomBound) return;

  const targetY = window.scrollY + targetRect.top - window.innerHeight * 0.34;
  state.lastAutoScrollMs = performance.now();
  window.scrollTo({ top: Math.max(0, targetY), behavior: "smooth" });
}

function applyActiveHighlight(t) {
  if (!state.doc) return;
  const blocks = state.doc.blocks;
  const bIdx = findBlockIndexAtTime(blocks, t);

  if (bIdx === -1) {
    if (state.lastActiveKey !== "none") {
      clearAllHighlights();
      state.lastActiveKey = "none";
    }
    return;
  }

  const blk = blocks[bIdx];
  const sIdx = binarySearchSpan(blk.sentences, t);
  const wIdx = binarySearchSpan(blk.words, t);
  const key = `${bIdx}:${sIdx}:${wIdx}`;

  if (key === state.lastActiveKey) return;
  const prevSentKey = state.lastActiveKey.split(":").slice(0, 2).join(":");
  const curSentKey = `${bIdx}:${sIdx}`;
  const sentenceChanged = prevSentKey !== curSentKey;
  state.lastActiveKey = key;

  if (blk.chapterIndex !== state.lastChapterIdx) {
    state.lastChapterIdx = blk.chapterIndex;
    el.sectionSelect.value = String(blk.chapterIndex);
  }

  const textNode = state.blockTextNodes[bIdx];
  const blockEl = state.blockEls[bIdx];
  if (!textNode || !blockEl) return;

  if (SUPPORTS_HIGHLIGHTS) {
    CSS.highlights.clear();
    let sentRect = null;

    if (sIdx !== -1) {
      const [, , c0, c1] = blk.sentences[sIdx];
      const sRange = new Range();
      sRange.setStart(textNode, Math.max(0, c0));
      sRange.setEnd(textNode, Math.min(textNode.length, c1));
      const sentHi = new Highlight(sRange);
      sentHi.priority = 0;
      CSS.highlights.set("active-sentence", sentHi);
      sentRect = sRange.getBoundingClientRect();
    }

    if (wIdx !== -1) {
      const [, , w0, w1] = blk.words[wIdx];
      const wRange = new Range();
      wRange.setStart(textNode, Math.max(0, w0));
      wRange.setEnd(textNode, Math.min(textNode.length, w1));
      const wordHi = new Highlight(wRange);
      wordHi.priority = 1;
      CSS.highlights.set("active-word", wordHi);
      if (!sentRect) sentRect = wRange.getBoundingClientRect();
    }

    if (sentenceChanged) {
      maybeAutoScroll(sentRect || blockEl.getBoundingClientRect());
    }
  } else {
    if (sentenceChanged || state.fallbackActiveBlockEl !== blockEl) {
      clearFallbackHighlight();
      state.fallbackActiveBlockEl = blockEl;
      state.fallbackOrigText = blk.text;
      blockEl.classList.add("block-active");
      if (sIdx !== -1) {
        const [, , c0, c1] = blk.sentences[sIdx];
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
}

function getClickOffsetInBlock(blockEl, textNode, clientX, clientY) {
  if (document.caretPositionFromPoint) {
    const pos = document.caretPositionFromPoint(clientX, clientY);
    if (pos && pos.offsetNode === textNode) return pos.offset;
  } else if (document.caretRangeFromPoint) {
    const range = document.caretRangeFromPoint(clientX, clientY);
    if (range && range.startContainer === textNode) return range.startOffset;
  }
  return -1;
}

function handleArticleClick(event) {
  if (!state.doc) return;
  const blockEl = event.target.closest("[data-block-index]");
  if (!blockEl) return;

  const bIdx = Number(blockEl.dataset.blockIndex);
  const blk = state.doc.blocks[bIdx];
  if (!blk) return;

  const textNode = state.blockTextNodes[bIdx];
  let targetTime = blk.start;

  if (textNode && blockEl.firstChild === textNode) {
    const offset = getClickOffsetInBlock(blockEl, textNode, event.clientX, event.clientY);
    if (offset >= 0 && blk.words.length > 0) {
      let bestWord = blk.words[0];
      let bestDist = Infinity;
      for (const w of blk.words) {
        const [, , c0, c1] = w;
        if (offset >= c0 && offset <= c1) {
          bestWord = w;
          break;
        }
        const dist = offset < c0 ? c0 - offset : offset - c1;
        if (dist < bestDist) {
          bestDist = dist;
          bestWord = w;
        }
      }
      targetTime = bestWord[0];
    }
  }

  seekTo(targetTime, true);
}

function seekTo(seconds, autoPlay = false) {
  const dur = el.audio.duration || state.doc?.duration || 0;
  const clamped = Math.max(0, Math.min(dur || seconds, seconds));
  el.audio.currentTime = clamped;
  syncSeekSliderUI(clamped, dur);
  applyActiveHighlight(clamped);
  savePlaybackTime(clamped, true);
  if (autoPlay && el.audio.paused) {
    el.audio.play().catch(() => {});
  }
}

function savePlaybackTime(sec, force = false) {
  if (!state.doc) return;
  const now = performance.now();
  if (!force && now - state.lastSaveMs < 1000) return;
  state.lastSaveMs = now;
  safeSetStorage(`reader:${state.doc.id}:time`, sec.toFixed(2));
}

function renderDocument(doc) {
  state.doc = doc;
  state.blockEls = new Array(doc.blocks.length);
  state.blockTextNodes = new Array(doc.blocks.length);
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
  let curSectionEl = null;
  let curSectionIdx = -1;
  let inCommonwealth = false;

  for (const blk of doc.blocks) {
    if (blk.chapterIndex !== curSectionIdx) {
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
    navigator.mediaSession.setActionHandler("play", () => el.audio.play());
    navigator.mediaSession.setActionHandler("pause", () => el.audio.pause());
    navigator.mediaSession.setActionHandler("seekbackward", () => seekTo(el.audio.currentTime - 10));
    navigator.mediaSession.setActionHandler("seekforward", () => seekTo(el.audio.currentTime + 10));
    navigator.mediaSession.setActionHandler("seekto", (d) => {
      if (typeof d.seekTime === "number") seekTo(d.seekTime);
    });
  }
}

async function loadChapter(chapterId) {
  const entry = state.chapters.find((c) => c.id === chapterId) || state.chapters[0];
  if (!entry) return;

  el.audio.pause();
  stopRaf();
  el.article.textContent = "Loading chapter...";

  const resp = await fetch(entry.dataUrl);
  if (!resp.ok) throw new Error(`Failed to load ${entry.dataUrl}: ${resp.status}`);
  const doc = await resp.json();

  renderDocument(doc);
  el.chapterSelect.value = entry.id;
  el.audio.src = entry.audioUrl;
  if (el.downloadM4b) {
    if (entry.m4bUrl) {
      el.downloadM4b.href = entry.m4bUrl;
      el.downloadM4b.download = entry.m4bFilename || "";
      el.downloadM4b.hidden = false;
    } else {
      el.downloadM4b.hidden = true;
    }
  }
  safeSetStorage(STORAGE_LAST_CHAPTER, entry.id);
  const nextUrl = new URL(window.location.href);
  nextUrl.searchParams.set("chapter", entry.id);
  history.replaceState(null, "", nextUrl);

  const savedSpeed = Number(safeGetStorage(STORAGE_SPEED) || "1");
  el.speedSelect.value = String(savedSpeed);
  el.audio.playbackRate = savedSpeed;

  const savedTime = Number(safeGetStorage(`reader:${doc.id}:time`) || "0");
  const initialTime = Number.isFinite(savedTime) && savedTime > 0 && savedTime < doc.duration ? savedTime : 0;

  syncSeekSliderUI(initialTime, doc.duration);
  el.audio.addEventListener(
    "loadedmetadata",
    () => {
      if (initialTime > 0) el.audio.currentTime = initialTime;
      el.audio.playbackRate = Number(el.speedSelect.value || "1");
      syncSeekSliderUI(el.audio.currentTime || initialTime, el.audio.duration || doc.duration);
      applyActiveHighlight(el.audio.currentTime || initialTime);
    },
    { once: true }
  );
  applyActiveHighlight(initialTime);
}

function tickRaf() {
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

function startRaf() {
  if (state.rafId === null) {
    state.rafId = requestAnimationFrame(tickRaf);
  }
}

function stopRaf() {
  if (state.rafId !== null) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
}

function markUserScrolled() {
  if (!state.followEnabled || el.audio.paused) return;
  if (performance.now() - state.lastAutoScrollMs < 750) return;
  setFollowEnabled(false);
}

async function init() {
  applyThemeFromStorage();
  window.addEventListener("storage", (e) => {
    if (e.key === STORAGE_COLOR_SCHEME) applyThemeFromStorage();
  });

  let fontPx = Number(safeGetStorage(STORAGE_FONT_PX) || "18");
  if (!Number.isFinite(fontPx)) fontPx = 18;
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
      el.audio.play().catch(() => {});
    } else {
      el.audio.pause();
    }
  });
  el.backBtn.addEventListener("click", () => seekTo(el.audio.currentTime - 10));
  el.fwdBtn.addEventListener("click", () => seekTo(el.audio.currentTime + 10));

  el.speedSelect.addEventListener("change", () => {
    const rate = Number(el.speedSelect.value || "1");
    el.audio.playbackRate = rate;
    safeSetStorage(STORAGE_SPEED, String(rate));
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
    loadChapter(el.chapterSelect.value).catch((err) => {
      el.article.textContent = `Error: ${err.message}`;
    });
  });

  el.seekSlider.addEventListener("pointerdown", () => {
    state.isScrubbing = true;
  });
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

  window.addEventListener("keydown", (e) => {
    const tag = e.target?.tagName;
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
  state.chapters = await resp.json();

  el.chapterSelect.replaceChildren();
  for (const ch of state.chapters) {
    const opt = document.createElement("option");
    opt.value = ch.id;
    opt.textContent = ch.title;
    el.chapterSelect.append(opt);
  }
  el.chapterSelect.disabled = state.chapters.length <= 1;

  if (state.chapters.length > 0) {
    const requested = new URLSearchParams(window.location.search).get("chapter");
    const saved = safeGetStorage(STORAGE_LAST_CHAPTER);
    const validIds = new Set(state.chapters.map((c) => c.id));
    const initialId = validIds.has(requested)
      ? requested
      : validIds.has(saved)
        ? saved
        : state.chapters[0].id;
    await loadChapter(initialId);
  } else {
    el.article.textContent = "No aligned chapters found.";
  }
}

init().catch((err) => {
  el.article.textContent = `Reader initialization failed: ${err.message}`;
});
