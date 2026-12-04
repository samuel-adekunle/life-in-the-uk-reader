#!/usr/bin/env python3
"""Section-aligned Gemini 3.8 TTS pipeline (supports Flex 50% discount) and audiobook builder."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_ROOT = REPO_ROOT / "work"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "audio_out"
KEY_FILE = Path.home() / ".config" / "gemini" / "api-key"

DEFAULT_MODEL = "gemini-3.8-flash-tts"
SAMPLE_RATE = 24000
CHANNELS = 1
SAMPLE_WIDTH = 2

TARGET_MIN_WORDS = 450
TARGET_MAX_WORDS = 600
HARD_MAX_WORDS = 700
ASSUMED_WPM = 150.0
CHAPTER_PAUSE_MS = 1200
SUBCHUNK_PAUSE_MS = 450

AUDIO_TOKENS_PER_SEC = 25.0
MODEL_PRICING_PER_1M = {
    ("gemini-3.8-flash-tts", "standard"): {"input": 0.50, "output_audio": 9.00},
    ("gemini-3.8-flash-tts", "flex"): {"input": 0.25, "output_audio": 4.50},
    ("gemini-3.8-flash-lite-tts", "standard"): {"input": 0.50, "output_audio": 6.00},
    ("gemini-3.8-flash-lite-tts", "flex"): {"input": 0.25, "output_audio": 3.00},
}

SOURCE_TYPO_REPLACEMENTS = (
    ("Antigua y Barbuda", "Antigua and Barbuda"),
    ("Trinidad y Tobago", "Trinidad and Tobago"),
    ("Send her victorious,", "Send him victorious,"),
)

INLINE_TAG_RE = re.compile(r"<(?:short|long)\s+pause>", re.IGNORECASE)
RETRY_IN_RE = re.compile(r"retry in (?:(\d+)m)?([0-9.]+)s", re.IGNORECASE)


def resolve_api_key() -> str | None:
    """Resolve Gemini API key from environment or ~/.config/gemini/api-key without logging it."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    if KEY_FILE.is_file():
        file_key = KEY_FILE.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    return None


def get_genai_client(api_key: str, timeout_sec: float = 600.0):
    """Lazily import google.genai and build a v1beta Interactions client."""
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "google-genai SDK is not installed. Run via:\n"
            '  uv run --with "google-genai>=2.25.0" python3 '
            f"{Path(__file__)}"
        ) from exc
    return genai.Client(
        api_key=api_key,
        http_options={
            "api_version": "v1beta",
            "timeout": int(timeout_sec * 1000),
            "retry_options": {"attempts": 1},
        },
    )


def apply_speech_fixes(text: str, fix_typos: bool) -> str:
    """Apply optional pronunciation fixes for known source typos (speech stream only)."""
    if not fix_typos:
        return text
    for wrong, right in SOURCE_TYPO_REPLACEMENTS:
        text = text.replace(wrong, right)
    return text


def count_spoken_words(speech_text: str) -> int:
    """Count spoken words excluding inline TTS pause tags and bullet glyphs."""
    cleaned = INLINE_TAG_RE.sub(" ", speech_text)
    return sum(1 for tok in cleaned.split() if tok != "•")


def format_heading_for_speech(text: str, tag: str) -> str:
    """Format a heading with clean terminal punctuation and pause tag."""
    pause = "<long pause>" if tag in ("h1", "h2") else "<short pause>"
    if text.endswith((".", "!", "?", ":")):
        return f"{text} {pause}"
    return f"{text}. {pause}"


def format_unit_blocks(unit_blocks: list[dict], fix_typos: bool) -> str:
    """Render an atomic group of blocks into clean, natural verbatim speech text."""
    if not unit_blocks:
        return ""

    first = unit_blocks[0]

    # Special case 1: Commonwealth members list
    if first["tag"] == "h4" and first["text"] == "Commonwealth members":
        heading = format_heading_for_speech(first["text"], "h4")
        countries = [apply_speech_fixes(b["text"], fix_typos) for b in unit_blocks[1:]]
        groups = [", ".join(countries[i : i + 10]) + "." for i in range(0, len(countries), 10)]
        return f"{heading}\n" + " <short pause> ".join(groups)

    # Special case 2: Population growth table
    if first["text"] == "Population growth in the UK":
        formatted_rows: list[str] = [f"{first['text']}. <short pause>"]
        for b in unit_blocks[1:]:
            row_txt = apply_speech_fixes(b["text"], fix_typos)
            if row_txt == "Year Population":
                continue
            m = re.match(r"^(\d{4})\s+(.+)$", row_txt)
            if m:
                formatted_rows.append(f"{m.group(1)}: {m.group(2)}. <short pause>")
            elif row_txt.startswith("Source:"):
                formatted_rows.append(f"{row_txt}.")
            else:
                formatted_rows.append(row_txt)
        return "\n".join(formatted_rows)

    # Special case 3: Quoted poem stanza (+ optional attribution line)
    if first["text"].startswith("‘") and len(unit_blocks) > 1:
        poem_lines: list[str] = []
        attr_line = ""
        for b in unit_blocks:
            t = apply_speech_fixes(b["text"], fix_typos)
            if t.startswith("(") and t.endswith(")"):
                attr_line = t
            else:
                poem_lines.append(t)
        stanza = "\n".join(poem_lines)
        if not stanza.endswith((".", "!", "?", ";", ":", "’", "'", '"', "”")):
            stanza = f"{stanza}."
        if attr_line:
            return f"{stanza}\n<short pause> {attr_line}. <short pause>"
        return f"{stanza} <short pause>"

    parts: list[str] = []
    i = 0
    while i < len(unit_blocks):
        blk = unit_blocks[i]
        tag = blk["tag"]
        txt = apply_speech_fixes(blk["text"], fix_typos)

        if tag in ("h1", "h2", "h3", "h4"):
            parts.append(format_heading_for_speech(txt, tag))
            i += 1
            continue

        if tag == "h6":
            cap = txt if txt.endswith((".", "!", "?", ";", ":")) else f"{txt}."
            parts.append(f"{cap} <short pause>")
            i += 1
            continue

        if txt.startswith("• "):
            bullet_lines: list[str] = []
            while i < len(unit_blocks) and unit_blocks[i]["text"].startswith("• "):
                item = apply_speech_fixes(unit_blocks[i]["text"][2:].strip(), fix_typos)
                if (
                    item
                    and not item.endswith((".", "!", "?", ";", ":", ","))
                    and not re.search(r"\b(?:or|and)$", item, re.IGNORECASE)
                ):
                    item += "."
                bullet_lines.append(item)
                i += 1
            parts.append(" <short pause> ".join(bullet_lines))
            continue

        parts.append(txt)
        i += 1

    return "\n\n".join(parts)


def group_chapter_into_units(chapter_blocks: list[dict]) -> list[list[dict]]:
    """Group a chapter's blocks into atomic indivisible speech units."""
    units: list[list[dict]] = []
    i = 0
    n = len(chapter_blocks)

    while i < n:
        blk = chapter_blocks[i]

        # Keep Commonwealth members list together
        if blk["tag"] == "h4" and blk["text"] == "Commonwealth members":
            j = i + 1
            while j < n and not chapter_blocks[j]["tag"].startswith("h"):
                j += 1
            units.append(chapter_blocks[i:j])
            i = j
            continue

        # Keep Population growth table together through Source line
        if blk["text"] == "Population growth in the UK":
            j = i + 1
            while j < n and not chapter_blocks[j]["tag"].startswith("h"):
                j += 1
                if chapter_blocks[j - 1]["text"].startswith("Source:"):
                    break
            units.append(chapter_blocks[i:j])
            i = j
            continue

        # Keep quoted poem stanza / multi-line quote + optional (...) attribution together
        if blk["text"].startswith("‘") and "’" not in blk["text"]:
            group = []
            while i < n and len(group) < 12:
                if group and chapter_blocks[i]["tag"] in ("h1", "h2", "h3", "h4", "h6"):
                    break
                group.append(chapter_blocks[i])
                ended = "’" in chapter_blocks[i]["text"]
                i += 1
                if ended:
                    if i < n and chapter_blocks[i]["text"].startswith("(") and chapter_blocks[i]["text"].endswith(")"):
                        group.append(chapter_blocks[i])
                        i += 1
                    break
            units.append(group)
            continue

        # Attach h1-h4 headings to the block (or bullet list) immediately following them
        if blk["tag"] in ("h1", "h2", "h3", "h4"):
            group = [blk]
            i += 1
            while i < n and chapter_blocks[i]["tag"] in ("h1", "h2", "h3", "h4"):
                group.append(chapter_blocks[i])
                i += 1
            if i < n:
                nxt = chapter_blocks[i]
                if nxt["text"].startswith("• "):
                    while i < n and chapter_blocks[i]["text"].startswith("• ") and sum(b["words"] for b in group) + chapter_blocks[i]["words"] <= 350:
                        group.append(chapter_blocks[i])
                        i += 1
                elif nxt["text"] != "Population growth in the UK" and not (
                    nxt["text"].startswith("‘") and "’" not in nxt["text"]
                ):
                    group.append(nxt)
                    i += 1
                    if nxt["text"].endswith(":") and i < n and chapter_blocks[i]["text"].startswith("• "):
                        while i < n and chapter_blocks[i]["text"].startswith("• ") and sum(b["words"] for b in group) + chapter_blocks[i]["words"] <= 350:
                            group.append(chapter_blocks[i])
                            i += 1
            units.append(group)
            continue

        # Keep a ":" lead-in paragraph attached to its following bullet items (up to 350 words)
        if blk["text"].endswith(":") and i + 1 < n and chapter_blocks[i + 1]["text"].startswith("• "):
            group = [blk]
            w_acc = blk["words"]
            i += 1
            while i < n and chapter_blocks[i]["text"].startswith("• ") and w_acc + chapter_blocks[i]["words"] <= 350:
                group.append(chapter_blocks[i])
                w_acc += chapter_blocks[i]["words"]
                i += 1
            units.append(group)
            continue

        # Keep standalone bullet run together (up to 350 words)
        if blk["text"].startswith("• "):
            group = []
            w_acc = 0
            while i < n and chapter_blocks[i]["text"].startswith("• ") and w_acc + chapter_blocks[i]["words"] <= 350:
                group.append(chapter_blocks[i])
                w_acc += chapter_blocks[i]["words"]
                i += 1
            units.append(group)
            continue

        units.append([blk])
        i += 1

    return units


def split_unit_group_if_oversized(units: list[list[dict]], max_words: int) -> list[list[dict]]:
    """Ensure no single atomic unit exceeds max_words."""
    out: list[list[dict]] = []
    for unit in units:
        w = sum(b["words"] for b in unit)
        if w <= max_words or len(unit) == 1:
            out.append(unit)
            continue
        cur: list[dict] = []
        cur_w = 0
        for blk in unit:
            if cur and cur_w + blk["words"] > max_words:
                out.append(cur)
                cur = [blk]
                cur_w = blk["words"]
            else:
                cur.append(blk)
                cur_w += blk["words"]
        if cur:
            out.append(cur)
    return out


def partition_units_balanced(units: list[list[dict]]) -> list[list[list[dict]]]:
    """Pack atomic units into balanced chunks preferring h3/h4 boundaries."""
    total_words = sum(b["words"] for u in units for b in u)
    if total_words <= 625:
        return [units]

    num_chunks = max(2, round(total_words / 520))
    if total_words / num_chunks > TARGET_MAX_WORDS:
        num_chunks += 1
    ideal_words = total_words / num_chunks

    chunks: list[list[list[dict]]] = []
    cur: list[list[dict]] = []
    cur_words = 0
    remaining_words = total_words

    for unit in units:
        u_words = sum(b["words"] for b in unit)
        starts_h3 = unit[0]["tag"] == "h3"
        starts_h4 = unit[0]["tag"] == "h4"

        should_split = False
        if cur:
            if cur_words + u_words > HARD_MAX_WORDS:
                should_split = True
            elif remaining_words >= TARGET_MIN_WORDS * 0.75:
                if cur_words + u_words > TARGET_MAX_WORDS and cur_words >= 320:
                    should_split = True
                elif starts_h3 and cur_words >= ideal_words * 0.78:
                    should_split = True
                elif starts_h4 and cur_words >= ideal_words * 0.88:
                    should_split = True
                elif cur_words >= ideal_words and (cur_words + u_words - ideal_words) > (ideal_words - cur_words):
                    should_split = True

        if should_split:
            chunks.append(cur)
            cur = [unit]
            cur_words = u_words
        else:
            cur.append(unit)
            cur_words += u_words

        remaining_words -= u_words

    if cur:
        if chunks and cur_words < 160:
            prev_words = sum(b["words"] for u in chunks[-1] for b in u)
            if prev_words + cur_words <= HARD_MAX_WORDS:
                chunks[-1].extend(cur)
            else:
                # Rebalance by moving trailing units from previous chunk so no tiny tail remains
                while len(chunks[-1]) > 1 and cur_words < 180:
                    moved = chunks[-1][-1]
                    moved_w = sum(b["words"] for b in moved)
                    if prev_words - moved_w < 220 or cur_words + moved_w > HARD_MAX_WORDS:
                        break
                    chunks[-1].pop()
                    cur.insert(0, moved)
                    prev_words -= moved_w
                    cur_words += moved_w
                chunks.append(cur)
        else:
            chunks.append(cur)

    return chunks


def build_chunks(blocks: list[dict], fix_typos: bool) -> list[dict]:
    """Create contiguous, section-aligned chunks covering every block 0..N-1."""
    chapters: dict[int, list[dict]] = {}
    for blk in blocks:
        chapters.setdefault(blk["chapter_index"], []).append(blk)

    chunks: list[dict] = []
    chunk_num = 0

    for ch_idx in sorted(chapters):
        ch_blocks = chapters[ch_idx]
        ch_title = ch_blocks[0]["chapter_title"]
        units = split_unit_group_if_oversized(group_chapter_into_units(ch_blocks), HARD_MAX_WORDS)
        grouped = partition_units_balanced(units)

        for part_idx, unit_group in enumerate(grouped):
            flat_blocks = [b for u in unit_group for b in u]
            speech_parts = [format_unit_blocks(u, fix_typos=fix_typos) for u in unit_group]
            speech_text = "\n\n".join(p for p in speech_parts if p)
            spoken_words = count_spoken_words(speech_text)
            raw_words = sum(b["words"] for b in flat_blocks)
            est_sec = (spoken_words / ASSUMED_WPM) * 60.0

            chunks.append(
                {
                    "chunk_id": f"chunk_{chunk_num:03d}",
                    "chunk_index": chunk_num,
                    "chapter_index": ch_idx,
                    "chapter_title": ch_title,
                    "is_chapter_start": part_idx == 0,
                    "block_start": flat_blocks[0]["index"],
                    "block_end": flat_blocks[-1]["index"],
                    "block_indices": [b["index"] for b in flat_blocks],
                    "raw_words": raw_words,
                    "spoken_words": spoken_words,
                    "est_duration_sec": round(est_sec, 1),
                    "est_audio_tokens": round(est_sec * AUDIO_TOKENS_PER_SEC),
                    "text": speech_text,
                }
            )
            chunk_num += 1

    verify_chunk_coverage(chunks, len(blocks))
    return chunks


def verify_chunk_coverage(chunks: list[dict], expected_blocks: int) -> None:
    """Assert contiguous, non-overlapping coverage of blocks 0..expected_blocks-1."""
    seen: list[int] = []
    for ch in chunks:
        if ch["spoken_words"] > HARD_MAX_WORDS:
            raise AssertionError(
                f"{ch['chunk_id']} exceeds {HARD_MAX_WORDS} spoken words ({ch['spoken_words']})"
            )
        seen.extend(ch["block_indices"])

    expected = list(range(expected_blocks))
    if seen != expected:
        missing = sorted(set(expected) - set(seen))
        dups = [x for x in set(seen) if seen.count(x) > 1]
        raise AssertionError(
            f"Chunk block coverage mismatch! total={len(seen)} expected={expected_blocks} "
            f"missing={missing[:10]} dups={dups[:10]}"
        )


def slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_") or "default"


def parse_retry_after(err_str: str) -> float | None:
    """Extract cooldown seconds from Gemini 429 error text."""
    m = RETRY_IN_RE.search(err_str)
    if not m:
        return None
    mins = float(m.group(1) or 0.0)
    secs = float(m.group(2))
    return mins * 60.0 + secs


def compute_chunk_hash(model: str, voice_id: str, style: str, text: str) -> str:
    payload = json.dumps({"model": model, "voice": voice_id, "style": style, "text": text}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def inspect_wav(wav_path: Path, spoken_words: int) -> dict:
    """Validate WAV container specs and compute duration + WPM."""
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        if ch != CHANNELS or sw != SAMPLE_WIDTH or sr != SAMPLE_RATE:
            raise ValueError(f"{wav_path.name}: unexpected WAV params (ch={ch}, sw={sw}, sr={sr})")
        if nframes <= 0:
            raise ValueError(f"{wav_path.name}: empty WAV (0 frames)")
        duration_s = nframes / float(sr)
    wpm = spoken_words / (duration_s / 60.0)
    return {"frames": nframes, "duration_sec": duration_s, "wpm": wpm}


def synthesize_chunk_with_retries(
    client,
    model: str,
    voice_id: str,
    style: str,
    service_tier: str,
    chunk: dict,
    out_wav: Path,
    max_retries: int,
    wpm_min: float,
    wpm_max: float,
    wpm_retries: int,
    strict_wpm: bool,
    timeout_sec: float = 600.0,
) -> dict:
    """Call Gemini TTS for one chunk with Flex/Standard service_tier, retries, and WPM checks."""
    text_item: dict = {"type": "text", "text": chunk["text"]}
    if style.strip():
        text_item["annotations"] = [{"type": "speech_metadata", "style": style.strip()}]

    wpm_attempt = 0
    while True:
        wav_bytes = b""
        for attempt in range(max_retries + 1):
            try:
                kwargs: dict = {
                    "model": model,
                    "input": [{"type": "user_input", "content": [text_item]}],
                    "response_format": {"type": "audio", "mime_type": "audio/wav", "sample_rate": SAMPLE_RATE},
                    "generation_config": {"speech_config": [{"voice": voice_id}]},
                    "store": False,
                    "timeout": timeout_sec,
                }
                if service_tier and service_tier != "standard":
                    kwargs["service_tier"] = service_tier

                interaction = client.interactions.create(**kwargs)
                audio_obj = getattr(interaction, "output_audio", None)
                if not audio_obj or not getattr(audio_obj, "data", None):
                    raise RuntimeError("Empty output_audio returned by Gemini TTS")
                raw_data = audio_obj.data
                wav_bytes = base64.b64decode(raw_data) if isinstance(raw_data, str) else bytes(raw_data)
                if not wav_bytes.startswith(b"RIFF"):
                    raise RuntimeError("Decoded audio payload is missing RIFF WAV header")
                break
            except Exception as exc:
                err_str = str(exc)
                err_lower = err_str.lower()
                if any(tok in err_lower for tok in ("per day", "free tier", "daily")):
                    raise RuntimeError(f"{chunk['chunk_id']} hit daily quota limit: {exc}") from exc
                if attempt >= max_retries:
                    raise RuntimeError(
                        f"{chunk['chunk_id']} failed after {max_retries + 1} attempts: {exc}"
                    ) from exc
                hint_s = parse_retry_after(err_str)
                sleep_s = (
                    min(75.0, hint_s + 2.0)
                    if hint_s is not None
                    else min(60.0, (2.0**attempt) + random.uniform(0.3, 1.2))
                )
                print(
                    f"  [RETRY {attempt + 1}/{max_retries}] {chunk['chunk_id']}: {exc}; sleeping {sleep_s:.1f}s",
                    file=sys.stderr,
                )
                time.sleep(sleep_s)

        tmp_wav = out_wav.with_suffix(".wav.tmp")
        tmp_wav.write_bytes(wav_bytes)
        stats = inspect_wav(tmp_wav, chunk["spoken_words"])
        wpm = stats["wpm"]

        if wpm_min <= wpm <= wpm_max:
            tmp_wav.replace(out_wav)
            return stats

        msg = (
            f"{chunk['chunk_id']} WPM={wpm:.1f} outside [{wpm_min}, {wpm_max}] "
            f"(words={chunk['spoken_words']}, dur={stats['duration_sec']:.1f}s)"
        )
        if wpm_attempt < wpm_retries:
            wpm_attempt += 1
            print(f"  [WARN] {msg}; regenerating ({wpm_attempt}/{wpm_retries})...", file=sys.stderr)
            tmp_wav.unlink(missing_ok=True)
            time.sleep(1.5)
            continue

        if strict_wpm:
            tmp_wav.unlink(missing_ok=True)
            raise RuntimeError(f"{msg} after {wpm_retries} WPM retries")

        print(f"  [WARN] Keeping flagged audio: {msg}", file=sys.stderr)
        tmp_wav.replace(out_wav)
        stats["wpm_flagged"] = True
        return stats


def escape_ffmeta(value: str) -> str:
    """Escape special characters required by FFmpeg FFMETADATA1."""
    for ch in ("\\", "=", ";", "#", "\n"):
        value = value.replace(ch, f"\\{ch}")
    return value


def build_master_and_encode(
    chunks: list[dict],
    chunk_wavs: list[Path],
    cache_dir: Path,
    output_dir: Path,
    output_basename: str,
) -> tuple[Path, Path]:
    """Concatenate PCM frames with chapter silence buffers, embed chapters, and encode M4B + MP3."""
    master_wav = cache_dir / "master.wav"
    ffmeta_path = cache_dir / "chapters.ffmeta"

    chapter_silence = b"\x00\x00" * int(SAMPLE_RATE * CHAPTER_PAUSE_MS / 1000)
    subchunk_silence = b"\x00\x00" * int(SAMPLE_RATE * SUBCHUNK_PAUSE_MS / 1000)

    expected_chapters = len({c["chapter_index"] for c in chunks})
    ch1_title = next((c["chapter_title"] for c in chunks if c["chapter_index"] == 1), "")
    chapters_meta: list[dict] = []
    cur_ms = 0
    cur_chapter_idx: int | None = None
    cur_chapter_title = ""
    cur_chapter_start_ms = 0

    with wave.open(str(master_wav), "wb") as out_wf:
        out_wf.setnchannels(CHANNELS)
        out_wf.setsampwidth(SAMPLE_WIDTH)
        out_wf.setframerate(SAMPLE_RATE)

        for i, (chunk, wav_path) in enumerate(zip(chunks, chunk_wavs)):
            if i > 0:
                pause_bytes = chapter_silence if chunk["is_chapter_start"] else subchunk_silence
                pause_ms = CHAPTER_PAUSE_MS if chunk["is_chapter_start"] else SUBCHUNK_PAUSE_MS
                out_wf.writeframes(pause_bytes)
                cur_ms += pause_ms

            if chunk["is_chapter_start"]:
                if cur_chapter_idx is not None:
                    chapters_meta.append(
                        {
                            "title": cur_chapter_title,
                            "start_ms": cur_chapter_start_ms,
                            "end_ms": cur_ms - (CHAPTER_PAUSE_MS if i > 0 else 0),
                        }
                    )
                cur_chapter_idx = chunk["chapter_index"]
                if cur_chapter_idx == 0:
                    if expected_chapters == 1:
                        cur_chapter_title = chunk["chapter_title"]
                    elif ch1_title.lower() == "introduction":
                        cur_chapter_title = "Overview"
                    else:
                        cur_chapter_title = "Introduction"
                else:
                    cur_chapter_title = f"{cur_chapter_idx}. {chunk['chapter_title']}"
                cur_chapter_start_ms = cur_ms

            with wave.open(str(wav_path), "rb") as in_wf:
                frames = in_wf.readframes(in_wf.getnframes())
                dur_ms = round(in_wf.getnframes() * 1000.0 / SAMPLE_RATE)
                out_wf.writeframes(frames)
                cur_ms += dur_ms

        if cur_chapter_idx is not None:
            chapters_meta.append(
                {
                    "title": cur_chapter_title,
                    "start_ms": cur_chapter_start_ms,
                    "end_ms": cur_ms,
                }
            )

    if len(chapters_meta) != expected_chapters:
        raise AssertionError(
            f"Expected {expected_chapters} chapter metadata entries, got {len(chapters_meta)}"
        )

    meta_lines = [
        ";FFMETADATA1",
        f"title={escape_ffmeta(output_basename)}",
        "artist=Life in the UK Test (3rd Edition)",
        "album=Life in the UK Test Prep",
        "",
    ]
    for ch in chapters_meta:
        meta_lines.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={ch['start_ms']}",
                f"END={ch['end_ms']}",
                f"title={escape_ffmeta(ch['title'])}",
                "",
            ]
        )
    ffmeta_path.write_text("\n".join(meta_lines), encoding="utf-8")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_m4b = output_dir / f"{output_basename}.m4b"
    out_mp3 = output_dir / f"{output_basename}.mp3"

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(master_wav),
            "-i",
            str(ffmeta_path),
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
            str(out_m4b),
        ],
        check=True,
    )

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(master_wav),
            "-i",
            str(ffmeta_path),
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
            str(out_mp3),
        ],
        check=True,
    )

    master_dur = cur_ms / 1000.0
    for final_file in (out_m4b, out_mp3):
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_chapters",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(final_file),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(probe.stdout)
        ch_count = len(info.get("chapters", []))
        dur_s = float(info["format"]["duration"])
        if ch_count != expected_chapters:
            raise AssertionError(
                f"{final_file.name}: expected {expected_chapters} chapters, got {ch_count}"
            )
        if abs(dur_s - master_dur) > 0.5:
            raise AssertionError(
                f"{final_file.name}: duration {dur_s:.2f}s differs from master {master_dur:.2f}s by >0.5s"
            )

    return out_m4b, out_mp3


def print_dry_run_summary(chunks: list[dict], model: str, service_tier: str) -> None:
    """Print chunk plan summary and cost estimate."""
    num_chapters = len({c["chapter_index"] for c in chunks})
    total_spoken = sum(c["spoken_words"] for c in chunks)
    max_spoken = max(c["spoken_words"] for c in chunks)
    min_spoken = min(c["spoken_words"] for c in chunks)
    total_est_sec = sum(c["est_duration_sec"] for c in chunks) + (
        (max(0, num_chapters - 1) * CHAPTER_PAUSE_MS + max(0, len(chunks) - num_chapters) * SUBCHUNK_PAUSE_MS) / 1000.0
    )
    total_est_min = total_est_sec / 60.0

    est_in_tokens = round(total_spoken * 1.35)
    est_out_tokens = round(total_est_sec * AUDIO_TOKENS_PER_SEC)
    rates = MODEL_PRICING_PER_1M.get((model, service_tier), MODEL_PRICING_PER_1M[(DEFAULT_MODEL, "flex")])
    est_cost = (est_in_tokens / 1e6) * rates["input"] + (est_out_tokens / 1e6) * rates["output_audio"]

    print(f"DRY RUN: model={model} service_tier={service_tier} chunks={len(chunks)} chapters={num_chapters}")
    print(f"Spoken words: total={total_spoken} min={min_spoken} max={max_spoken} (hard limit={HARD_MAX_WORDS})")
    print(f"Estimated duration: {total_est_min:.1f} min ({total_est_sec:.0f}s)")
    print(
        f"Estimated Paid-tier ({service_tier}) cost: ${est_cost:.2f} "
        f"(~{est_in_tokens:,} input tokens, ~{est_out_tokens:,} audio tokens)"
    )
    print("\nChunk breakdown:")
    for c in chunks:
        mark = "*" if c["is_chapter_start"] else " "
        print(
            f"  {mark} {c['chunk_id']} | ch={c['chapter_index']:2d} | blocks={c['block_start']:3d}..{c['block_end']:3d} "
            f"| spoken_words={c['spoken_words']:3d} | est={c['est_duration_sec']:5.1f}s | {c['chapter_title']}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate chapter audiobook via Gemini 3.8 TTS.")
    parser.add_argument("--chapter-id", default="chapter1")
    parser.add_argument("--blocks-json", type=Path, default=WORK_ROOT / "chapter1_blocks.json")
    parser.add_argument("--chunks-json", type=Path, default=WORK_ROOT / "chapter1_chunks.json")
    parser.add_argument("--cache-root", type=Path, default=WORK_ROOT / "chapter1_tts_cache")
    parser.add_argument("--output-basename", default="chapter1")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--voice", default="en-gb-training-2")
    parser.add_argument("--style", default="")
    parser.add_argument("--service-tier", choices=["flex", "standard"], default="flex")
    parser.add_argument("--fix-source-typos", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--wpm-min", type=float, default=95.0)
    parser.add_argument("--wpm-max", type=float, default=215.0)
    parser.add_argument("--wpm-retries", type=int, default=2)
    parser.add_argument("--strict-wpm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.blocks_json.is_file():
        raise FileNotFoundError(f"Missing {args.blocks_json}")

    blocks = json.loads(args.blocks_json.read_text(encoding="utf-8"))
    chunks = build_chunks(blocks, fix_typos=args.fix_source_typos)
    args.chunks_json.write_text(json.dumps(chunks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.dry_run:
        print_dry_run_summary(chunks, model=args.model, service_tier=args.service_tier)
        return

    api_key = resolve_api_key()
    if not api_key:
        raise RuntimeError("Gemini API key not found in GEMINI_API_KEY or ~/.config/gemini/api-key")

    client = get_genai_client(api_key, timeout_sec=args.timeout)
    voice_id = args.voice.strip()
    print(f"Using chapter={args.chapter_id} model={args.model} voice={voice_id} service_tier={args.service_tier}")

    cache_dir = args.cache_root / f"{slugify(args.model)}_{slugify(voice_id)}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    manifest: dict = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    chunk_wavs: list[Path] = []
    flagged_chunks: list[str] = []

    for idx, chunk in enumerate(chunks):
        cid = chunk["chunk_id"]
        out_wav = cache_dir / f"{cid}.wav"
        c_hash = compute_chunk_hash(args.model, voice_id, args.style, chunk["text"])
        cached = manifest.get(cid)

        if not args.force and cached and cached.get("hash") == c_hash and out_wav.is_file():
            stats = inspect_wav(out_wav, chunk["spoken_words"])
            print(f"[{idx + 1}/{len(chunks)}] CACHED {cid}: {stats['duration_sec']:.1f}s ({stats['wpm']:.1f} WPM)")
            chunk_wavs.append(out_wav)
            continue

        print(
            f"[{idx + 1}/{len(chunks)}] SYNTH {cid} (ch {chunk['chapter_index']}, {chunk['spoken_words']} words)...",
            flush=True,
        )
        stats = synthesize_chunk_with_retries(
            client=client,
            model=args.model,
            voice_id=voice_id,
            style=args.style,
            service_tier=args.service_tier,
            chunk=chunk,
            out_wav=out_wav,
            max_retries=args.max_retries,
            wpm_min=args.wpm_min,
            wpm_max=args.wpm_max,
            wpm_retries=args.wpm_retries,
            strict_wpm=args.strict_wpm,
            timeout_sec=args.timeout,
        )
        if stats.get("wpm_flagged"):
            flagged_chunks.append(cid)

        manifest[cid] = {"hash": c_hash, **stats}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"  OK {cid}: {stats['duration_sec']:.1f}s ({stats['wpm']:.1f} WPM)")
        chunk_wavs.append(out_wav)

        if idx < len(chunks) - 1 and args.delay > 0:
            time.sleep(args.delay)

    out_m4b, out_mp3 = build_master_and_encode(
        chunks=chunks,
        chunk_wavs=chunk_wavs,
        cache_dir=cache_dir,
        output_dir=args.output_dir,
        output_basename=args.output_basename,
    )
    print(f"\nDONE:\n  M4B: {out_m4b}\n  MP3: {out_mp3}")
    if flagged_chunks:
        print(f"FLAGGED WPM CHUNKS: {flagged_chunks}", file=sys.stderr)


if __name__ == "__main__":
    main()
