# AGENTS.md: `life-in-the-uk-reader` Operating Rules

Word- and sentence-highlighted audio reader served via Cloudflare Workers Static Assets (`public/`) and Cloudflare R2 (`life-in-the-uk-audio`, `src/worker.ts`) at `https://lifeintheuk.samuel-adekunle.software/`.

## 1. Local Development & Verification

- Install dependencies: `bun install`
- Typecheck: `bun run typecheck` (`tsc --noEmit -p tsconfig.worker.json && tsc --noEmit -p tsconfig.frontend.json && tsc --noEmit -p tsconfig.pipeline.json`)
- Unit tests: `bun test`
- Build frontend bundle (`frontend/app.ts` -> `public/app.js`): `bun run build`
- Local Worker + R2 dev server: `bun run dev`
- Verify before proposing changes: `bun install && bun run typecheck && bun test && bun run build`

## 2. Deployment, Quota & VCS Guardrails

- **Confirm before production deploys:** Never run `bun run deploy` (`wrangler deploy`), `bun run upload:audio`, or live `pipeline/` Gemini TTS/transcription scripts against production Cloudflare Workers/R2 or paid Gemini APIs without explicit user confirmation.
- **Secrets:** Never commit `.env*`, Wrangler tokens, or `CLOUDFLARE_API_TOKEN`.
- **VCS:** Colocated Jujutsu (`jj`) + Git (`~/.gemini/config/repo-skills/jj-vcs/SKILL.md`). Delegated OpenCode workers must not run `jj commit`, `git commit`, or `git push`; inside a linked Git worktree (no `.jj/`), do not run `jj` commands.
