# AGENTS.md: `life-in-the-uk-reader` Operating Rules

Word- and sentence-highlighted audio reader served via Cloudflare Workers Static Assets (`public/`) and Cloudflare R2 (`life-in-the-uk-audio`, `src/worker.js`) at `https://lifeintheuk.samuel-adekunle.software/`.

## 1. Local Development & Verification

- Install dependencies: `npm install`
- Local Worker + R2 dev server: `npm run dev`
- Validate JS/Worker syntax before proposing changes (`node --check src/worker.js public/app.js`).

## 2. Deployment, Quota & VCS Guardrails

- **Confirm before production deploys:** Never run `npm run deploy` (`wrangler deploy`), `npm run upload:audio`, or live `pipeline/` Gemini TTS/transcription scripts against production Cloudflare Workers/R2 or paid Gemini APIs without explicit user confirmation.
- **Secrets:** Never commit `.env*`, Wrangler tokens, or `CLOUDFLARE_API_TOKEN`.
- **VCS:** Colocated Jujutsu (`jj`) + Git (`~/.gemini/config/repo-skills/jj-vcs/SKILL.md`). Delegated OpenCode workers must not run `jj commit`, `git commit`, or `git push`; inside a linked Git worktree (no `.jj/`), do not run `jj` commands.
