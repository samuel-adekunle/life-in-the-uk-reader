# Life in the UK Audio Reader

Word- and sentence-highlighted audio reader and chapter-marked audiobooks for all 5 chapters of *Life in the United Kingdom: A Guide for New Residents* (3rd Edition).

- **Live Reader:** [https://lifeintheuk.samuel-adekunle.software](https://lifeintheuk.samuel-adekunle.software)
- **Offline Downloads (`.mp3` and chapter-marked `.m4b`):** [GitHub Releases (`v1.0.0`)](https://github.com/samuel-adekunle/life-in-the-uk-reader/releases/tag/v1.0.0)

## Features

- **Synchronized Word & Sentence Highlighting:** Uses the CSS Custom Highlight API (`CSS.highlights`) for word and sentence highlighting with a sentence-level DOM `<mark>` fallback for browsers without Custom Highlight support, synchronized cleanly to audio playback via `requestAnimationFrame`.
- **Click-to-Seek & Chapter Navigation:** Tap or click any word or sentence to jump playback directly there, switch chapters via the chapter dropdown, jump across sections via the section dropdown, and resume automatically per chapter from `localStorage` or `?chapter=<id>`.
- **Listening Ergonomics:** Adjustable playback speed (`0.75x` to `2.0x`), configurable text size (`A-` / `A+`), light and dark themes, auto-follow toggle with scroll pause recovery, keyboard shortcuts (`Space`, `Left`/`Right` arrows, `F`), and OS lock-screen controls via `navigator.mediaSession`.
- **Audiobook Downloads:** Direct `M4B` download button in the top bar for chapter-marked 96 kbps AAC audiobooks compatible with Apple Books and Pocket Casts.

## Architecture (Cloudflare Workers + R2)

The application splits static reader assets from large audio binaries so everything serves from one origin at zero egress cost:

- **Cloudflare Workers Static Assets (`public/`):** Serves `index.html`, `icon.svg`, `styles.css`, `app.js` (compiled from `frontend/app.ts` via `bun run build`), and aligned chapter transcripts (`public/data/chapters.json`, `chapter1.json` through `chapter5.json`).
- **Cloudflare R2 (`life-in-the-uk-audio`) + `src/worker.ts`:** Streams all 5 MP3 files (`222.65 MiB` total) over `/audio/chapterN.mp3` with `HTTP 206 Partial Content`, `Accept-Ranges: bytes`, `416 Range Not Satisfiable`, and immutable cache headers (bypassing Workers Static Assets' 25 MiB per-file limit), and serves all 5 M4B audiobooks (`175.94 MiB` total) with `Content-Disposition: attachment`.

## Local Development

1. Install dependencies:
   ```bash
   bun install
   ```
2. Download the `.mp3` and `.m4b` files from [Release `v1.0.0`](https://github.com/samuel-adekunle/life-in-the-uk-reader/releases/tag/v1.0.0) into `./audio/` and rename each asset to `chapter1.mp3`..`chapter5.mp3` and `chapter1.m4b`..`chapter5.m4b` (GitHub Release asset filenames replace spaces with dots, e.g. `Life.in.the.UK.-.Chapter.1.The.Values.and.Principles.of.the.UK.mp3`, which `scripts/upload_r2.sh` does not currently match), then seed local R2 storage for Miniflare:
   ```bash
   bunx wrangler r2 object put life-in-the-uk-audio/chapter1.mp3 --file ./audio/chapter1.mp3 --content-type audio/mpeg --local
   bunx wrangler r2 object put life-in-the-uk-audio/chapter1.m4b --file ./audio/chapter1.m4b --content-type audio/mp4 --local
   ```
   *(Repeat for Chapters 2 through 5.)*
3. Build, verify, and start the local Worker and R2 dev server:
   ```bash
   bun run typecheck && bun test
   bun run dev
   ```

## Production Deployment (Cloudflare)

Authenticate Wrangler (`bunx wrangler login` or export `CLOUDFLARE_API_TOKEN` with `Workers Scripts: Edit`, `Workers R2 Storage: Edit`, `Workers Routes: Edit`, and `DNS: Edit` permissions), upload all 10 audio assets to remote R2, and deploy:

```bash
bun run upload:audio ./audio
bun run deploy
```

## Audio & Forced-Alignment Pipeline (`pipeline/`)

Audio was synthesized and word-aligned offline before publishing static JSON timings:

- [`pipeline/generate_chapter_audio.ts`](./pipeline/generate_chapter_audio.ts): Groups structured chapter blocks into TTS chunks, synthesizes British English speech via `gemini-3.8-flash-tts` (`--service-tier flex`), validates speaking rate (`WPM`), and packages `master.wav` into chapter-marked `.m4b` (96 kbps AAC) and `.mp3` (128 kbps) files via `ffmpeg`.
- [`pipeline/align_chapter.ts`](./pipeline/align_chapter.ts): Runs chunked transcription via `gemini-3.5-transcribe` with sample-accurate silence splitting and sliding-window TPM rate pacing, monotonically aligns ASR words back onto verbatim reference blocks with sequence matching, and writes `public/data/chapterN.json`. (In the published `v1.0.0` data, 1 of Chapter 3's 30 chunks hit the Tier 1 daily request cap and was locally aligned with `faster-whisper` `small.en`, achieving a `97.5%` reference word match.)

## Licensing & Attribution

- **Source code (`src/`, `frontend/`, `public/*.{html,css,js,svg}`, `pipeline/`, `scripts/`):** Released under the [MIT License](./LICENSE).
- **Handbook text & derived audio:** Text is sourced from *Life in the United Kingdom: A Guide for New Residents* (3rd Edition, Crown copyright). Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
