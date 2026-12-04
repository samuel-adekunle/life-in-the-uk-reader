#!/usr/bin/env python3
"""Forced word-level alignment for Life in the UK audiobook chapters using gemini-3.5-transcribe."""

from __future__ import annotations

import argparse
import difflib
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_ROOT = REPO_ROOT / "work"
PUBLIC_DATA_DIR = REPO_ROOT / "public" / "data"
ALIGN_CACHE_ROOT = WORK_ROOT / "align_cache"
KEY_FILE = Path.home() / ".config" / "gemini" / "api-key"

DEFAULT_BLOCKS_JSON = WORK_ROOT / "chapter1_blocks.json"
DEFAULT_CHUNKS_JSON = WORK_ROOT / "chapter1_chunks.json"
DEFAULT_WAV_CACHE = WORK_ROOT / "tts_cache"
DEFAULT_AUDIO_FILE = REPO_ROOT / "audio_out" / "chapter1.mp3"

SAMPLE_RATE = 24000
CHAPTER_PAUSE_FRAMES = int(SAMPLE_RATE * 1200 / 1000)
SUBCHUNK_PAUSE_FRAMES = int(SAMPLE_RATE * 450 / 1000)

ABBREV_RE = re.compile(r"\b(?:St|Dr|Mr|Mrs|Ms|Prof|Rev|No|e\.g|i\.e|R\.A|etc)\.$", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r'([.!?]["’”\)]?)(\s+)(?=[A-Z‘“"\'(0-9])')
WORD_RE = re.compile(r"\S+")
RETRY_IN_RE = re.compile(r"retry in (?:(\d+)m)?([0-9.]+)s", re.IGNORECASE)
THREAD_LOCAL = threading.local()

AUDIO_TOKENS_PER_SEC = 32.0
TPM_LIMIT_BUDGET = 9000.0
TPM_WINDOW_SEC = 62.0
MAX_SEGMENT_SEC = 250.0


class SlidingTPMPacer:
    """Thread-safe sliding window rate limiter for Gemini 10k TPM audio input."""

    def __init__(self, limit: float = TPM_LIMIT_BUDGET, window_sec: float = TPM_WINDOW_SEC):
        self.limit = limit
        self.window_sec = window_sec
        self.events: deque[tuple[float, float]] = deque()
        self.lock = threading.Lock()

    def acquire(self, est_tokens: float) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                while self.events and now - self.events[0][0] >= self.window_sec:
                    self.events.popleft()
                used = sum(tok for _, tok in self.events)
                if not self.events or used + est_tokens <= self.limit:
                    self.events.append((now, est_tokens))
                    return
                wait_s = max(0.5, (self.events[0][0] + self.window_sec) - now + 0.5)
            time.sleep(wait_s)


def parse_retry_after(err_str: str) -> float | None:
    """Extract cooldown seconds from Gemini 429 error text."""
    m = RETRY_IN_RE.search(err_str)
    if not m:
        return None
    mins = float(m.group(1) or 0.0)
    secs = float(m.group(2))
    return mins * 60.0 + secs


def split_wav_at_silence(wav_path: Path, out_dir: Path, max_seg_sec: float = MAX_SEGMENT_SEC) -> list[tuple[Path, float]]:
    """Split WAV > max_seg_sec at the quietest 200ms silence gap near midpoint."""
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw_frames = wf.readframes(nframes)

    dur = nframes / float(sr)
    if dur <= max_seg_sec:
        return [(wav_path, 0.0)]

    # Search middle [40%, 60%] for the 200ms window with minimum sum of |sample|
    samples = struct.unpack(f"<{nframes}h", raw_frames)
    win = int(sr * 0.2)
    step = int(sr * 0.05)
    lo = int(nframes * 0.40)
    hi = max(lo + step, int(nframes * 0.60) - win)

    best_pos = nframes // 2
    best_energy = float("inf")
    for pos in range(lo, hi, step):
        energy = sum(abs(s) for s in samples[pos : pos + win])
        if energy < best_energy:
            best_energy = energy
            best_pos = pos + win // 2

    split_frame = best_pos
    split_sec = split_frame / float(sr)
    byte_split = split_frame * ch * sw

    segments = []
    for idx, (offset_s, seg_bytes) in enumerate(
        [(0.0, raw_frames[:byte_split]), (split_sec, raw_frames[byte_split:])]
    ):
        seg_path = out_dir / f"{wav_path.stem}_part{idx}.wav"
        with wave.open(str(seg_path), "wb") as out_wf:
            out_wf.setnchannels(ch)
            out_wf.setsampwidth(sw)
            out_wf.setframerate(sr)
            out_wf.writeframes(seg_bytes)
        segments.append((seg_path, offset_s))
    return segments


def resolve_api_key() -> str:
    """Resolve Gemini API key from environment or ~/.config/gemini/api-key without logging it."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    if KEY_FILE.is_file():
        file_key = KEY_FILE.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    raise RuntimeError("Gemini API key not found in GEMINI_API_KEY or ~/.config/gemini/api-key")


def get_thread_client(api_key: str):
    """Create one thread-local google.genai v1beta client per worker thread."""
    client = getattr(THREAD_LOCAL, "client", None)
    if client is None:
        from google import genai

        client = genai.Client(
            api_key=api_key,
            http_options={
                "api_version": "v1beta",
                "timeout": 120000,
                "retry_options": {"attempts": 1},
            },
        )
        THREAD_LOCAL.client = client
    return client


def parse_offset_seconds(val) -> float:
    """Parse Gemini word_info offset ('1.234s', numeric, or timedelta) into float seconds."""
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    if hasattr(val, "total_seconds"):
        return float(val.total_seconds())
    s = str(val).strip()
    if s.endswith("s"):
        s = s[:-1]
    return float(s)


def normalize_word(token: str) -> str:
    """Normalize token to lowercase alphanumeric for SequenceMatcher alignment."""
    norm = re.sub(r"[^a-z0-9]", "", token.lower())
    return norm


def split_sentences(text: str, tag: str) -> list[tuple[int, int]]:
    """Compute clean character spans [start, end) for sentences within a block."""
    n = len(text)
    if n == 0:
        return []
    start_offset = 2 if text.startswith("• ") else 0
    if tag.startswith("h") or text.startswith("• ") or "\n" in text:
        return [(start_offset, n)]

    spans: list[tuple[int, int]] = []
    cur_start = start_offset
    for m in SENTENCE_SPLIT_RE.finditer(text):
        end_pos = m.end(1)
        prefix = text[cur_start:end_pos]
        if ABBREV_RE.search(prefix):
            continue
        spans.append((cur_start, end_pos))
        cur_start = m.end(2)
    if cur_start < n:
        spans.append((cur_start, n))
    return spans or [(start_offset, n)]


def tokenize_block_words(text: str) -> list[tuple[int, int, str]]:
    """Extract non-bullet word spans [(char_start, char_end, norm)] from verbatim block text."""
    words: list[tuple[int, int, str]] = []
    for m in WORD_RE.finditer(text):
        raw = m.group(0)
        if raw == "•":
            continue
        norm = normalize_word(raw)
        if not norm:
            continue
        words.append((m.start(), m.end(), norm))
    return words


def compute_chunk_offsets(chunks: list[dict], wav_cache_dir: Path) -> list[dict]:
    """Reconstruct exact sample-accurate chunk start/end offsets matching master.wav."""
    cur_frames = 0
    offsets: list[dict] = []
    for i, chunk in enumerate(chunks):
        if i > 0:
            cur_frames += CHAPTER_PAUSE_FRAMES if chunk["is_chapter_start"] else SUBCHUNK_PAUSE_FRAMES
        wav_path = wav_cache_dir / f"{chunk['chunk_id']}.wav"
        if not wav_path.is_file():
            raise FileNotFoundError(f"Missing chunk WAV: {wav_path}")
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getframerate() != SAMPLE_RATE or wf.getnchannels() != 1:
                raise ValueError(f"Unexpected WAV format in {wav_path}")
            nframes = wf.getnframes()
        start_s = cur_frames / float(SAMPLE_RATE)
        cur_frames += nframes
        end_s = cur_frames / float(SAMPLE_RATE)
        offsets.append(
            {
                "chunk_id": chunk["chunk_id"],
                "wav_path": wav_path,
                "start": start_s,
                "end": end_s,
                "duration": end_s - start_s,
            }
        )

    total_sec = cur_frames / float(SAMPLE_RATE)
    master_wav = wav_cache_dir / "master.wav"
    if master_wav.is_file():
        with wave.open(str(master_wav), "rb") as wf:
            master_sec = wf.getnframes() / float(wf.getframerate())
        if abs(total_sec - master_sec) > 0.05:
            raise AssertionError(
                f"Reconstructed duration {total_sec:.3f}s mismatches master.wav {master_sec:.3f}s"
            )
    return offsets


def extract_word_annotations(response) -> tuple[list[dict], int]:
    """Extract monotonic word_info timestamps and raw count from a Gemini 3.5 Transcribe response."""
    words: list[dict] = []
    raw_count = 0
    max_start = 0.0
    for step in getattr(response, "steps", None) or []:
        for content in getattr(step, "content", None) or []:
            for ann in getattr(content, "annotations", None) or []:
                if getattr(ann, "type", None) != "word_info":
                    continue
                raw_count += 1
                txt = getattr(ann, "text", "") or ""
                norm = normalize_word(txt)
                start_s = parse_offset_seconds(getattr(ann, "start_offset", None))
                end_s = parse_offset_seconds(getattr(ann, "end_offset", None))
                if end_s < start_s:
                    end_s = start_s
                if start_s < max_start - 1.5:
                    continue
                max_start = max(max_start, start_s)
                if norm:
                    words.append({"text": txt, "norm": norm, "start": start_s, "end": end_s})
    return words, raw_count


def transcribe_segment(
    api_key: str,
    seg_label: str,
    wav_path: Path,
    pacer: SlidingTPMPacer,
    max_retries: int = 6,
) -> list[dict]:
    """Upload one <=160s WAV segment as 64k MP3 and return word_info timestamps."""
    client = get_thread_client(api_key)
    with wave.open(str(wav_path), "rb") as wf:
        seg_dur = wf.getnframes() / float(wf.getframerate())
    est_tokens = seg_dur * AUDIO_TOKENS_PER_SEC + 150.0

    with tempfile.TemporaryDirectory() as td:
        mp3_path = Path(td) / f"{seg_label}.mp3"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(wav_path),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "64k",
                "-ac",
                "1",
                str(mp3_path),
            ],
            check=True,
        )

        words: list[dict] = []
        for attempt in range(max_retries + 1):
            pacer.acquire(est_tokens)
            uploaded = None
            try:
                uploaded = client.files.upload(file=str(mp3_path))
                response = client.interactions.create(
                    model="gemini-3.5-transcribe",
                    input=[
                        {
                            "type": "audio",
                            "uri": uploaded.uri,
                            "mime_type": uploaded.mime_type or "audio/mp3",
                        }
                    ],
                    generation_config={
                        "transcription_config": {
                            "language_codes": ["en-GB"],
                            "mode": {
                                "type": "verbatim",
                                "timestamp_granularities": ["word"],
                            },
                        }
                    },
                    store=False,
                    timeout=120.0,
                )
                words, raw_count = extract_word_annotations(response)
                if not words:
                    raise RuntimeError(
                        f"{seg_label}: 0 word_info annotations returned (output_text={getattr(response, 'output_text', None)!r})"
                    )
                max_plausible = max(50, int(seg_dur * 5.0))
                if raw_count > max_plausible:
                    raise RuntimeError(
                        f"{seg_label}: probable ASR loop ({raw_count} raw words > {max_plausible} for {seg_dur:.1f}s)"
                    )
                return words
            except Exception as exc:
                err_str = str(exc)
                err_l = err_str.lower()
                if any(tok in err_l for tok in ("per day", "free tier", "daily")):
                    raise RuntimeError(f"{seg_label} hit daily quota limit: {exc}") from exc
                if attempt >= max_retries:
                    raise RuntimeError(f"{seg_label} transcription failed after {max_retries + 1} tries: {exc}") from exc
                hint_s = parse_retry_after(err_str)
                sleep_s = (hint_s + 2.0) if hint_s is not None else min(60.0, (2.0**attempt) + random.uniform(0.5, 1.5))
                print(f"  [RETRY {attempt + 1}/{max_retries}] {seg_label}: sleeping {sleep_s:.1f}s ({exc})", file=sys.stderr)
                time.sleep(sleep_s)
            finally:
                if uploaded is not None and getattr(uploaded, "name", None):
                    try:
                        client.files.delete(name=uploaded.name)
                    except Exception:
                        pass
        return words


def transcribe_chunk(
    api_key: str,
    chunk_id: str,
    wav_path: Path,
    cache_path: Path,
    pacer: SlidingTPMPacer,
    max_retries: int = 6,
) -> list[dict]:
    """Transcribe one chunk WAV (splitting >160s chunks cleanly at silence) with JSON cache."""
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(cached, list) and cached:
            return cached

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as split_td:
        segments = split_wav_at_silence(wav_path, Path(split_td))
        words: list[dict] = []
        for idx, (seg_wav, offset_s) in enumerate(segments):
            label = chunk_id if len(segments) == 1 else f"{chunk_id}_p{idx}"
            seg_words = transcribe_segment(api_key, label, seg_wav, pacer=pacer, max_retries=max_retries)
            for w in seg_words:
                words.append(
                    {
                        "text": w["text"],
                        "norm": w["norm"],
                        "start": round(w["start"] + offset_s, 3),
                        "end": round(w["end"] + offset_s, 3),
                    }
                )

    tmp_cache = cache_path.with_suffix(".json.tmp")
    tmp_cache.write_text(json.dumps(words, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_cache.replace(cache_path)
    return words


def align_chunk_words(
    ref_norms: list[str],
    asr_words: list[dict],
    chunk_start: float,
    chunk_end: float,
) -> tuple[list[tuple[float, float]], int]:
    """Monotonically align reference words to global timestamps inside [chunk_start, chunk_end]."""
    n_ref = len(ref_norms)
    if n_ref == 0:
        return [], 0

    asr_norms = [w["norm"] for w in asr_words]
    matcher = difflib.SequenceMatcher(None, ref_norms, asr_norms, autojunk=False)

    matched: list[tuple[float, float] | None] = [None] * n_ref
    matched_count = 0
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            r_idx = block.a + offset
            a_idx = block.b + offset
            aw = asr_words[a_idx]
            s = max(chunk_start, min(chunk_end, chunk_start + aw["start"]))
            e = max(s, min(chunk_end, chunk_start + aw["end"]))
            matched[r_idx] = (s, e)
            matched_count += 1

    # Interpolate unmatched gaps linearly between nearest matched anchors
    out: list[tuple[float, float]] = [(0.0, 0.0)] * n_ref
    i = 0
    while i < n_ref:
        if matched[i] is not None:
            out[i] = matched[i]  # type: ignore[assignment]
            i += 1
            continue
        gap_start_idx = i
        while i < n_ref and matched[i] is None:
            i += 1
        gap_end_idx = i  # exclusive
        gap_len = gap_end_idx - gap_start_idx

        left_t = out[gap_start_idx - 1][1] if gap_start_idx > 0 else chunk_start
        right_t = matched[gap_end_idx][0] if gap_end_idx < n_ref and matched[gap_end_idx] is not None else chunk_end
        if right_t < left_t:
            right_t = left_t
        span = right_t - left_t
        step = span / gap_len if gap_len else 0.0
        for k in range(gap_len):
            ws = left_t + k * step
            we = left_t + (k + 1) * step if step > 0 else ws + 0.04
            out[gap_start_idx + k] = (ws, min(chunk_end, max(ws, we)))

    # Enforce strict monotonicity & minimum non-zero width
    prev_start = chunk_start
    for idx in range(n_ref):
        s, e = out[idx]
        if s < prev_start:
            s = prev_start
        if e <= s:
            e = min(chunk_end, s + 0.02)
        out[idx] = (round(s, 3), round(e, 3))
        prev_start = s

    return out, matched_count


def build_aligned_reader_json(
    chapter_id: str,
    blocks: list[dict],
    chunks: list[dict],
    offsets: list[dict],
    asr_by_chunk: dict[str, list[dict]],
    audio_url: str,
) -> tuple[dict, dict]:
    """Assemble aligned reader JSON and verify coverage and match rates."""
    block_lookup = {b["index"]: b for b in blocks}
    aligned_blocks: dict[int, dict] = {}
    total_ref = 0
    total_matched = 0
    per_chunk_stats: list[dict] = []

    for chunk, off in zip(chunks, offsets):
        cid = chunk["chunk_id"]
        asr_words = asr_by_chunk[cid]
        chunk_blocks = [block_lookup[idx] for idx in chunk["block_indices"]]

        ref_tokens_flat: list[tuple[int, int, int, str]] = []  # (block_idx, c0, c1, norm)
        block_tokens: dict[int, list[tuple[int, int]]] = {}
        for blk in chunk_blocks:
            toks = tokenize_block_words(blk["text"])
            block_tokens[blk["index"]] = []
            for c0, c1, norm in toks:
                tok_pos = len(ref_tokens_flat)
                ref_tokens_flat.append((blk["index"], c0, c1, norm))
                block_tokens[blk["index"]].append((tok_pos, c0, c1))  # type: ignore[arg-type]

        ref_norms = [t[3] for t in ref_tokens_flat]
        word_times, matched_count = align_chunk_words(
            ref_norms=ref_norms,
            asr_words=asr_words,
            chunk_start=off["start"],
            chunk_end=off["end"],
        )
        match_rate = (matched_count / len(ref_norms)) if ref_norms else 1.0
        total_ref += len(ref_norms)
        total_matched += matched_count
        per_chunk_stats.append(
            {
                "chunk_id": cid,
                "ref_words": len(ref_norms),
                "asr_words": len(asr_words),
                "matched": matched_count,
                "match_rate": round(match_rate * 100, 1),
            }
        )
        if match_rate < 0.50:
            raise AssertionError(
                f"{cid}: ASR alignment match rate too low ({match_rate * 100:.1f}% < 50%)"
            )

        for blk in chunk_blocks:
            b_idx = blk["index"]
            b_text = blk["text"]
            w_entries: list[list] = []
            for tok_pos, c0, c1 in block_tokens[b_idx]:
                ws, we = word_times[tok_pos]
                w_entries.append([ws, we, c0, c1])

            s_spans = split_sentences(b_text, blk["tag"])
            s_entries: list[list] = []
            for s_c0, s_c1 in s_spans:
                in_sent = [w for w in w_entries if w[2] >= s_c0 and w[3] <= s_c1]
                if in_sent:
                    s_start, s_end = in_sent[0][0], in_sent[-1][1]
                elif w_entries:
                    s_start, s_end = w_entries[0][0], w_entries[-1][1]
                else:
                    s_start, s_end = round(off["start"], 3), round(off["end"], 3)
                s_entries.append([s_start, s_end, s_c0, s_c1])

            b_start = w_entries[0][0] if w_entries else round(off["start"], 3)
            b_end = w_entries[-1][1] if w_entries else round(off["end"], 3)
            aligned_blocks[b_idx] = {
                "index": b_idx,
                "chapterIndex": blk["chapter_index"],
                "tag": blk["tag"],
                "text": b_text,
                "start": b_start,
                "end": b_end,
                "sentences": s_entries,
                "words": w_entries,
            }

    if len(aligned_blocks) != len(blocks):
        raise AssertionError(f"Aligned {len(aligned_blocks)} blocks, expected {len(blocks)}")

    ordered_blocks = [aligned_blocks[i] for i in range(len(blocks))]
    total_duration = round(offsets[-1]["end"], 3)

    num_chapters = len({b["chapter_index"] for b in blocks})
    ch1_title = next((b["chapter_title"] for b in blocks if b["chapter_index"] == 1), "")

    # Build chapter index list with start/end derived from actual block boundaries
    chapters_map: dict[int, dict] = {}
    for blk_raw, blk_al in zip(blocks, ordered_blocks):
        ch_idx = blk_raw["chapter_index"]
        if ch_idx not in chapters_map:
            if ch_idx == 0:
                if num_chapters == 1:
                    title = blk_raw["chapter_title"]
                elif ch1_title.lower() == "introduction":
                    title = "Overview"
                else:
                    title = "Introduction"
            else:
                title = f"{ch_idx}. {blk_raw['chapter_title']}"
            chapters_map[ch_idx] = {
                "index": ch_idx,
                "title": title,
                "start": blk_al["start"],
                "end": blk_al["end"],
                "blockIndex": blk_al["index"],
            }
        else:
            chapters_map[ch_idx]["end"] = blk_al["end"]

    chapters_list = [chapters_map[k] for k in sorted(chapters_map)]
    if chapters_list:
        chapters_list[0]["start"] = 0.0
        for i in range(len(chapters_list) - 1):
            chapters_list[i]["end"] = chapters_list[i + 1]["start"]
        chapters_list[-1]["end"] = total_duration

    overall_rate = (total_matched / total_ref) if total_ref else 1.0
    if overall_rate < 0.70:
        raise AssertionError(f"Overall alignment match rate {overall_rate * 100:.1f}% < 70%")

    reader_doc = {
        "id": chapter_id,
        "title": blocks[0]["text"],
        "audioUrl": audio_url,
        "duration": total_duration,
        "chapters": chapters_list,
        "blocks": ordered_blocks,
    }
    stats = {
        "total_ref_words": total_ref,
        "total_matched": total_matched,
        "overall_match_pct": round(overall_rate * 100, 1),
        "duration": total_duration,
        "per_chunk": per_chunk_stats,
    }
    return reader_doc, stats


def update_chapters_registry(
    registry_path: Path,
    chapter_id: str,
    title: str,
    data_url: str,
    audio_url: str,
    m4b_url: str | None = None,
    m4b_filename: str | None = None,
) -> None:
    """Upsert chapter entry in public/data/chapters.json without local filesystem paths."""
    entries: list[dict] = []
    if registry_path.is_file():
        entries = json.loads(registry_path.read_text(encoding="utf-8"))
    entry: dict = {
        "id": chapter_id,
        "title": title,
        "dataUrl": data_url,
        "audioUrl": audio_url,
    }
    if m4b_url:
        entry["m4bUrl"] = m4b_url
    if m4b_filename:
        entry["m4bFilename"] = m4b_filename
    entries = [e for e in entries if e.get("id") != chapter_id]
    entries.append(entry)
    entries.sort(key=lambda e: e["id"])
    registry_path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Align audiobook chunks to verbatim blocks.")
    parser.add_argument("--chapter-id", default="chapter1")
    parser.add_argument("--blocks-json", type=Path, default=DEFAULT_BLOCKS_JSON)
    parser.add_argument("--chunks-json", type=Path, default=DEFAULT_CHUNKS_JSON)
    parser.add_argument("--wav-cache-dir", type=Path, default=DEFAULT_WAV_CACHE)
    parser.add_argument("--audio-file", type=Path, default=DEFAULT_AUDIO_FILE, help="Deprecated local reference flag.")
    parser.add_argument("--m4b-filename", default="", help="Optional download filename for chapter .m4b.")
    parser.add_argument("--out-json", type=Path, default=PUBLIC_DATA_DIR / "chapter1.json")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-chunks", type=int, default=0, help="If >0, test only first N chunks and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    blocks = json.loads(args.blocks_json.read_text(encoding="utf-8"))
    chunks = json.loads(args.chunks_json.read_text(encoding="utf-8"))
    offsets = compute_chunk_offsets(chunks, args.wav_cache_dir)
    api_key = resolve_api_key()
    align_cache_dir = ALIGN_CACHE_ROOT / args.chapter_id
    pacer = SlidingTPMPacer()

    target_pairs = list(zip(chunks, offsets))
    if args.max_chunks > 0:
        target_pairs = target_pairs[: args.max_chunks]

    asr_by_chunk: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(
                transcribe_chunk,
                api_key,
                ch["chunk_id"],
                off["wav_path"],
                align_cache_dir / f"{ch['chunk_id']}.json",
                pacer,
            ): ch["chunk_id"]
            for ch, off in target_pairs
        }
        for fut in as_completed(futs):
            cid = futs[fut]
            words = fut.result()
            asr_by_chunk[cid] = words
            print(f"ASR OK {cid}: {len(words)} words", flush=True)

    if args.max_chunks > 0:
        ch, off = target_pairs[0]
        b_lookup = {b["index"]: b for b in blocks}
        ref_norms = [t[2] for idx in ch["block_indices"] for t in tokenize_block_words(b_lookup[idx]["text"])]
        _, matched = align_chunk_words(ref_norms, asr_by_chunk[ch["chunk_id"]], off["start"], off["end"])
        print(
            f"PROBE {ch['chunk_id']}: ref={len(ref_norms)} asr={len(asr_by_chunk[ch['chunk_id']])} "
            f"matched={matched} ({matched / len(ref_norms) * 100:.1f}%)"
        )
        return

    audio_url = f"/audio/{args.chapter_id}.mp3"
    data_url = f"/data/{args.chapter_id}.json"
    reader_doc, stats = build_aligned_reader_json(
        chapter_id=args.chapter_id,
        blocks=blocks,
        chunks=chunks,
        offsets=offsets,
        asr_by_chunk=asr_by_chunk,
        audio_url=audio_url,
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(reader_doc, ensure_ascii=False) + "\n", encoding="utf-8")
    m4b_url = f"/audio/{args.chapter_id}.m4b"
    update_chapters_registry(
        registry_path=args.out_json.parent / "chapters.json",
        chapter_id=args.chapter_id,
        title=reader_doc["title"],
        data_url=data_url,
        audio_url=audio_url,
        m4b_url=m4b_url,
        m4b_filename=args.m4b_filename or None,
    )

    print(
        f"\nALIGNED {args.chapter_id}: blocks={len(reader_doc['blocks'])} "
        f"chapters={len(reader_doc['chapters'])} duration={stats['duration']:.2f}s "
        f"match={stats['total_matched']}/{stats['total_ref_words']} ({stats['overall_match_pct']}%)"
    )
    for row in stats["per_chunk"]:
        print(
            f"  {row['chunk_id']}: {row['matched']}/{row['ref_words']} ({row['match_rate']}%) "
            f"[asr={row['asr_words']}]"
        )


if __name__ == "__main__":
    main()
