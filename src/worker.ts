const CHAPTER_IDS = ["chapter1", "chapter2", "chapter3", "chapter4", "chapter5"] as const;

export interface AudioEntry {
  readonly contentType: string;
  readonly downloadFilename?: string;
}

export interface Env {
  AUDIO_BUCKET: R2Bucket;
  ASSETS: Fetcher;
}

const AUDIO_ALLOWLIST: Readonly<Record<string, AudioEntry>> = {
  "chapter1.mp3": { contentType: "audio/mpeg" },
  "chapter2.mp3": { contentType: "audio/mpeg" },
  "chapter3.mp3": { contentType: "audio/mpeg" },
  "chapter4.mp3": { contentType: "audio/mpeg" },
  "chapter5.mp3": { contentType: "audio/mpeg" },
  "chapter1.m4b": {
    contentType: "audio/mp4",
    downloadFilename: "Life in the UK - Chapter 1 (The Values and Principles of the UK).m4b",
  },
  "chapter2.m4b": {
    contentType: "audio/mp4",
    downloadFilename: "Life in the UK - Chapter 2 (What is the UK).m4b",
  },
  "chapter3.m4b": {
    contentType: "audio/mp4",
    downloadFilename: "Life in the UK - Chapter 3 (A Long and Illustrious History).m4b",
  },
  "chapter4.m4b": {
    contentType: "audio/mp4",
    downloadFilename: "Life in the UK - Chapter 4 (A Modern, Thriving Society).m4b",
  },
  "chapter5.m4b": {
    contentType: "audio/mp4",
    downloadFilename: "Life in the UK - Chapter 5 (The UK Government, the Law and Your Role).m4b",
  },
};

type ResolvedRange =
  | { readonly unsatisfiable: true }
  | { readonly unsatisfiable: false; readonly start: number; readonly end: number; readonly len: number };

function buildAudioHeaders(entry: AudioEntry, etag?: string): Headers {
  const headers = new Headers();
  headers.set("Content-Type", entry.contentType);
  headers.set("Accept-Ranges", "bytes");
  headers.set("Cache-Control", "public, max-age=31536000, immutable");
  if (etag) {
    headers.set("ETag", etag);
  }
  if (entry.downloadFilename) {
    headers.set("Content-Disposition", `attachment; filename="${entry.downloadFilename}"`);
  }
  return headers;
}

export function parseSingleByteRangeStart(rangeHeader: string | null): number | null {
  if (!rangeHeader) {
    return null;
  }
  const match = /^bytes=(\d+)-(\d*)$/i.exec(rangeHeader.trim());
  return match ? Number(match[1]) : null;
}

export function resolveRangeBounds(range: R2Range | undefined, totalSize: number): ResolvedRange | null {
  if (!range || typeof range !== "object") {
    return null;
  }
  let start = -1;
  let len = 0;
  if ("offset" in range && typeof range.offset === "number") {
    start = range.offset;
    len = "length" in range && typeof range.length === "number" ? range.length : totalSize - start;
  } else if ("length" in range && typeof range.length === "number") {
    start = 0;
    len = range.length;
  } else if ("suffix" in range && typeof range.suffix === "number") {
    len = Math.min(range.suffix, totalSize);
    start = totalSize - len;
  } else {
    return null;
  }
  const end = start + len - 1;
  if (start < 0 || len <= 0 || start >= totalSize || end >= totalSize) {
    return { unsatisfiable: true };
  }
  return { unsatisfiable: false, start, end, len };
}

function rangeNotSatisfiable(size: number): Response {
  return new Response("Range Not Satisfiable", {
    status: 416,
    headers: {
      "Content-Range": `bytes */${size}`,
      "Accept-Ranges": "bytes",
    },
  });
}

async function handleAudioRequest(request: Request, env: Env, rawKey: string): Promise<Response> {
  if (request.method !== "GET" && request.method !== "HEAD") {
    return new Response("Method Not Allowed", {
      status: 405,
      headers: { Allow: "GET, HEAD" },
    });
  }

  let key: string;
  try {
    key = decodeURIComponent(rawKey);
  } catch {
    return new Response("Not Found", { status: 404 });
  }

  const entry = Object.hasOwn(AUDIO_ALLOWLIST, key) ? AUDIO_ALLOWLIST[key] : undefined;
  if (!entry) {
    return new Response("Not Found", { status: 404 });
  }

  if (request.method === "HEAD") {
    const head = await env.AUDIO_BUCKET.head(key);
    if (head === null) {
      return new Response("Not Found", { status: 404 });
    }
    const headers = buildAudioHeaders(entry, head.httpEtag);
    headers.set("Content-Length", String(head.size));
    return new Response(null, { status: 200, headers });
  }

  const useRange = request.headers.has("Range") && !request.headers.has("If-Range");
  let object: R2ObjectBody | null;
  try {
    object = await env.AUDIO_BUCKET.get(key, useRange ? { range: request.headers } : undefined);
  } catch (error) {
    const msg = error instanceof Error ? error.message : String(error);
    if (
      msg.includes("(10039)") ||
      /\brange\b.*\bnot satisfiable\b|\binvalid\s+range\b|\bunsatisfiable\s+range\b/i.test(msg)
    ) {
      const head = await env.AUDIO_BUCKET.head(key);
      if (head === null) {
        return new Response("Not Found", { status: 404 });
      }
      return rangeNotSatisfiable(head.size);
    }
    throw error;
  }

  if (object === null) {
    return new Response("Not Found", { status: 404 });
  }

  const reqStart = useRange ? parseSingleByteRangeStart(request.headers.get("Range")) : null;
  if (reqStart !== null && reqStart >= object.size) {
    await object.body.cancel();
    return rangeNotSatisfiable(object.size);
  }

  const headers = buildAudioHeaders(entry, object.httpEtag);
  let status = 200;

  if (useRange && object.range) {
    const resolved = resolveRangeBounds(object.range, object.size);
    if (resolved?.unsatisfiable) {
      await object.body.cancel();
      return rangeNotSatisfiable(object.size);
    }
    if (resolved) {
      status = 206;
      headers.set("Content-Range", `bytes ${resolved.start}-${resolved.end}/${object.size}`);
      headers.set("Content-Length", String(resolved.len));
    } else {
      headers.set("Content-Length", String(object.size));
    }
  } else {
    headers.set("Content-Length", String(object.size));
  }

  return new Response(object.body, { status, headers });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);

    if (url.pathname === "/health") {
      return Response.json({ status: "ok", chapters: CHAPTER_IDS });
    }

    if (url.pathname === "/api/chapters") {
      return env.ASSETS.fetch(new Request(new URL("/data/chapters.json", url), request));
    }

    if (url.pathname.startsWith("/audio/")) {
      return handleAudioRequest(request, env, url.pathname.slice("/audio/".length));
    }

    return env.ASSETS.fetch(request);
  },
} satisfies ExportedHandler<Env>;
