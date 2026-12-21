#!/usr/bin/env bash
set -euo pipefail

AUDIO_DIR="${1:-./audio}"
BUCKET_NAME="life-in-the-uk-audio"

if [ ! -d "$AUDIO_DIR" ]; then
  echo "Error: audio directory not found: $AUDIO_DIR" >&2
  echo "Usage: bash scripts/upload_r2.sh /path/to/audio_dir" >&2
  exit 1
fi

WORKERS_ENV="${XDG_CONFIG_HOME:-$HOME/.config}/cloudflare/workers.env"
if [ -z "${CLOUDFLARE_API_TOKEN:-}" ] && [ -f "$WORKERS_ENV" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$WORKERS_ENV"
  set +a
fi

resolve_chapter_file() {
  local chapter_num="$1"
  local ext="$2"
  local short_path="$AUDIO_DIR/chapter${chapter_num}.${ext}"
  if [ -f "$short_path" ]; then
    printf '%s\n' "$short_path"
    return 0
  fi

  local matches=()
  while IFS= read -r -d '' match; do
    matches+=("$match")
  done < <(find "$AUDIO_DIR" -maxdepth 1 -type f \( -name "Life in the UK - Chapter ${chapter_num} (*).${ext}" -o -name "Life.in.the.UK.-.Chapter.${chapter_num}.*.${ext}" \) -print0)

  if [ "${#matches[@]}" -eq 1 ]; then
    printf '%s\n' "${matches[0]}"
    return 0
  fi

  echo "Error: expected 1 .${ext} file for Chapter ${chapter_num} in $AUDIO_DIR (found ${#matches[@]})" >&2
  return 1
}

if ! create_err="$(bunx wrangler r2 bucket create "$BUCKET_NAME" 2>&1)"; then
  if printf '%s' "$create_err" | grep -qiE 'already exists|\b10004\b'; then
    echo "Bucket $BUCKET_NAME already exists; continuing."
  else
    echo "Error: failed to create or access R2 bucket $BUCKET_NAME:" >&2
    printf '%s\n' "$create_err" >&2
    exit 1
  fi
fi

for ext in mp3 m4b; do
  if [ "$ext" = "mp3" ]; then
    mime="audio/mpeg"
  else
    mime="audio/mp4"
  fi
  for n in 1 2 3 4 5; do
    src_file="$(resolve_chapter_file "$n" "$ext")"
    key="chapter${n}.${ext}"
    echo "Uploading $key <- $src_file ($mime)"
    bunx wrangler r2 object put "${BUCKET_NAME}/${key}" \
      --file "$src_file" \
      --content-type "$mime" \
      --cache-control "public, max-age=31536000, immutable" \
      --remote
  done
done

echo "All 10 audio objects uploaded to r2://${BUCKET_NAME}."
