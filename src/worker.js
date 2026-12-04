const CHAPTER_IDS = ["chapter1", "chapter2", "chapter3", "chapter4", "chapter5"];

const AUDIO_ALLOWLIST = {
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

function buildAudioHeaders(entry, etag) {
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

function parseSingleByteRangeStart(rangeHeader) {
  if (!rangeHeader) {
    return null;
  }
  const match = /^bytes=(\d+)-(\d*)$/i.exec(rangeHeader.trim());
  return match ? Number(match[1]) : null;
}

function resolveRangeBounds(range, totalSize) {
  if (!range || typeof range !== "object") {
    return null;
  }
  let start = -1;
  let len = 0;
  if (typeof range.offset === "number") {
    start = range.offset;
    len = typeof range.length === "number" ? range.length : totalSize - start;
  } else if (typeof range.suffix === "number") {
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

function rangeNotSatisfiable(size) {
  return new Response("Range Not Satisfiable", {
    status: 416,
    headers: {
      "Content-Range": `bytes */${size}`,
      "Accept-Ranges": "bytes",
    },
  });
}

async function handleAudioRequest(request, env, rawKey) {
  if (request.method !== "GET" && request.method !== "HEAD") {
    return new Response("Method Not Allowed", {
      status: 405,
      headers: { Allow: "GET, HEAD" },
    });
  }

  let key;
  try {
    key = decodeURIComponent(rawKey);
  } catch {
    return new Response("Not Found", { status: 404 });
  }

  if (!Object.hasOwn(AUDIO_ALLOWLIST, key)) {
    return new Response("Not Found", { status: 404 });
  }
  const entry = AUDIO_ALLOWLIST[key];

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
  let object;
  try {
    object = await env.AUDIO_BUCKET.get(key, useRange ? { range: request.headers } : undefined);
  } catch (error) {
    const msg = error instanceof Error ? error.message : String(error);
    if (msg.includes("(10039)") || msg.toLowerCase().includes("range")) {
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
    await object.body?.cancel?.();
    return rangeNotSatisfiable(object.size);
  }

  const headers = buildAudioHeaders(entry, object.httpEtag);
  let status = 200;

  if (useRange && object.range) {
    const resolved = resolveRangeBounds(object.range, object.size);
    if (resolved?.unsatisfiable) {
      await object.body?.cancel?.();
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
  async fetch(request, env) {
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
};
