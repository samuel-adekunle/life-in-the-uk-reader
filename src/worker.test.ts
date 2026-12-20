import { describe, expect, it } from "bun:test";
import worker, { parseSingleByteRangeStart, resolveRangeBounds, type Env } from "./worker";

interface MockObject {
  readonly data: Uint8Array;
  readonly httpEtag: string;
}

function createMockEnv(objects: Readonly<Record<string, MockObject>>): {
  env: Env;
  assetRequests: Request[];
  getOptions: (R2GetOptions | undefined)[];
} {
  const assetRequests: Request[] = [];
  const getOptions: (R2GetOptions | undefined)[] = [];

  const bucket = {
    async head(key: string): Promise<R2Object | null> {
      const obj = objects[key];
      if (!obj) return null;
      return {
        key,
        size: obj.data.byteLength,
        httpEtag: obj.httpEtag,
      } as unknown as R2Object;
    },
    async get(key: string, options?: R2GetOptions): Promise<R2ObjectBody | null> {
      getOptions.push(options);
      const obj = objects[key];
      if (!obj) return null;
      const total = obj.data.byteLength;

      let slice = obj.data;
      let range: R2Range | undefined;

      if (options?.range instanceof Headers) {
        const header = options.range.get("Range");
        const match = header ? /^bytes=(\d*)-(\d*)$/i.exec(header.trim()) : null;
        if (match) {
          const startStr = match[1] ?? "";
          const endStr = match[2] ?? "";
          if (startStr === "" && endStr !== "") {
            const suffix = Number(endStr);
            const len = Math.min(suffix, total);
            slice = obj.data.subarray(total - len, total);
            range = { suffix };
          } else if (startStr !== "") {
            const start = Number(startStr);
            if (start >= total) {
              throw new Error("The requested range is not satisfiable (10039)");
            }
            const end = endStr !== "" ? Math.min(Number(endStr), total - 1) : total - 1;
            const len = end - start + 1;
            slice = obj.data.subarray(start, end + 1);
            range = { offset: start, length: len };
          }
        }
      }

      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(slice);
          controller.close();
        },
      });

      return {
        key,
        size: total,
        httpEtag: obj.httpEtag,
        range,
        body,
      } as unknown as R2ObjectBody;
    },
  } as unknown as R2Bucket;

  const assets = {
    async fetch(input: RequestInfo | URL): Promise<Response> {
      const req = input instanceof Request ? input : new Request(input);
      assetRequests.push(req);
      return new Response(`asset:${new URL(req.url).pathname}`, { status: 200 });
    },
  } as unknown as Fetcher;

  return {
    env: { AUDIO_BUCKET: bucket, ASSETS: assets },
    assetRequests,
    getOptions,
  };
}

const MP3_BYTES = new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
const M4B_BYTES = new Uint8Array([10, 11, 12, 13, 14]);

describe("parseSingleByteRangeStart", () => {
  it("extracts start byte for open and closed ranges", () => {
    expect(parseSingleByteRangeStart("bytes=0-99")).toBe(0);
    expect(parseSingleByteRangeStart("bytes=42-")).toBe(42);
    expect(parseSingleByteRangeStart("  BYTES=10-20 ")).toBe(10);
  });

  it("returns null for missing, suffix, or multi-range headers", () => {
    expect(parseSingleByteRangeStart(null)).toBeNull();
    expect(parseSingleByteRangeStart("bytes=-500")).toBeNull();
    expect(parseSingleByteRangeStart("bytes=0-1, 4-5")).toBeNull();
  });
});

describe("resolveRangeBounds", () => {
  it("resolves offset+length, open offset, length-only, and suffix ranges", () => {
    expect(resolveRangeBounds({ offset: 2, length: 4 }, 10)).toEqual({
      unsatisfiable: false,
      start: 2,
      end: 5,
      len: 4,
    });
    expect(resolveRangeBounds({ offset: 7 }, 10)).toEqual({
      unsatisfiable: false,
      start: 7,
      end: 9,
      len: 3,
    });
    expect(resolveRangeBounds({ length: 3 }, 10)).toEqual({
      unsatisfiable: false,
      start: 0,
      end: 2,
      len: 3,
    });
    expect(resolveRangeBounds({ suffix: 4 }, 10)).toEqual({
      unsatisfiable: false,
      start: 6,
      end: 9,
      len: 4,
    });
  });

  it("flags out-of-bounds ranges as unsatisfiable", () => {
    expect(resolveRangeBounds({ offset: 10, length: 1 }, 10)).toEqual({ unsatisfiable: true });
    expect(resolveRangeBounds({ offset: 8, length: 5 }, 10)).toEqual({ unsatisfiable: true });
    expect(resolveRangeBounds({ suffix: 0 }, 10)).toEqual({ unsatisfiable: true });
    expect(resolveRangeBounds(undefined, 10)).toBeNull();
  });
});

describe("worker.fetch", () => {
  it("serves /health with ok status and chapter list", async () => {
    const { env } = createMockEnv({});
    const res = await worker.fetch(new Request("https://example.com/health"), env);
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({
      status: "ok",
      chapters: ["chapter1", "chapter2", "chapter3", "chapter4", "chapter5"],
    });
  });

  it("rewrites /api/chapters to /data/chapters.json on ASSETS", async () => {
    const { env, assetRequests } = createMockEnv({});
    const res = await worker.fetch(new Request("https://example.com/api/chapters"), env);
    expect(res.status).toBe(200);
    expect(await res.text()).toBe("asset:/data/chapters.json");
    expect(assetRequests).toHaveLength(1);
  });

  it("delegates non-worker paths to ASSETS", async () => {
    const { env } = createMockEnv({});
    const res = await worker.fetch(new Request("https://example.com/styles.css"), env);
    expect(res.status).toBe(200);
    expect(await res.text()).toBe("asset:/styles.css");
  });

  it("streams full MP3 with immutable cache headers and content-length", async () => {
    const { env } = createMockEnv({
      "chapter1.mp3": { data: MP3_BYTES, httpEtag: '"etag-1"' },
    });
    const res = await worker.fetch(new Request("https://example.com/audio/chapter1.mp3"), env);
    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Type")).toBe("audio/mpeg");
    expect(res.headers.get("Accept-Ranges")).toBe("bytes");
    expect(res.headers.get("Cache-Control")).toBe("public, max-age=31536000, immutable");
    expect(res.headers.get("ETag")).toBe('"etag-1"');
    expect(res.headers.get("Content-Length")).toBe("10");
    expect(res.headers.get("Content-Disposition")).toBeNull();
    expect(new Uint8Array(await res.arrayBuffer())).toEqual(MP3_BYTES);
  });

  it("sets attachment Content-Disposition on M4B downloads", async () => {
    const { env } = createMockEnv({
      "chapter2.m4b": { data: M4B_BYTES, httpEtag: '"etag-2"' },
    });
    const res = await worker.fetch(new Request("https://example.com/audio/chapter2.m4b"), env);
    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Type")).toBe("audio/mp4");
    expect(res.headers.get("Content-Disposition")).toBe(
      'attachment; filename="Life in the UK - Chapter 2 (What is the UK).m4b"',
    );
    expect(res.headers.get("Content-Length")).toBe("5");
  });

  it("supports HTTP 206 byte-range streaming and suffix ranges", async () => {
    const { env } = createMockEnv({
      "chapter1.mp3": { data: MP3_BYTES, httpEtag: '"etag-1"' },
    });

    const partial = await worker.fetch(
      new Request("https://example.com/audio/chapter1.mp3", {
        headers: { Range: "bytes=2-5" },
      }),
      env,
    );
    expect(partial.status).toBe(206);
    expect(partial.headers.get("Content-Range")).toBe("bytes 2-5/10");
    expect(partial.headers.get("Content-Length")).toBe("4");
    expect(new Uint8Array(await partial.arrayBuffer())).toEqual(new Uint8Array([2, 3, 4, 5]));

    const suffix = await worker.fetch(
      new Request("https://example.com/audio/chapter1.mp3", {
        headers: { Range: "bytes=-3" },
      }),
      env,
    );
    expect(suffix.status).toBe(206);
    expect(suffix.headers.get("Content-Range")).toBe("bytes 7-9/10");
    expect(suffix.headers.get("Content-Length")).toBe("3");
    expect(new Uint8Array(await suffix.arrayBuffer())).toEqual(new Uint8Array([7, 8, 9]));
  });

  it("ignores Range when If-Range is present", async () => {
    const { env, getOptions } = createMockEnv({
      "chapter1.mp3": { data: MP3_BYTES, httpEtag: '"etag-1"' },
    });
    const res = await worker.fetch(
      new Request("https://example.com/audio/chapter1.mp3", {
        headers: { Range: "bytes=2-5", "If-Range": '"etag-1"' },
      }),
      env,
    );
    expect(res.status).toBe(200);
    expect(getOptions[0]).toBeUndefined();
    expect(res.headers.get("Content-Length")).toBe("10");
  });

  it("returns 416 when range start is beyond EOF", async () => {
    const { env } = createMockEnv({
      "chapter1.mp3": { data: MP3_BYTES, httpEtag: '"etag-1"' },
    });
    const res = await worker.fetch(
      new Request("https://example.com/audio/chapter1.mp3", {
        headers: { Range: "bytes=99-120" },
      }),
      env,
    );
    expect(res.status).toBe(416);
    expect(res.headers.get("Content-Range")).toBe("bytes */10");
    expect(res.headers.get("Accept-Ranges")).toBe("bytes");
  });

  it("supports HEAD requests with metadata and empty body", async () => {
    const { env } = createMockEnv({
      "chapter1.mp3": { data: MP3_BYTES, httpEtag: '"etag-1"' },
    });
    const res = await worker.fetch(
      new Request("https://example.com/audio/chapter1.mp3", { method: "HEAD" }),
      env,
    );
    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Length")).toBe("10");
    expect(res.headers.get("ETag")).toBe('"etag-1"');
    expect(await res.text()).toBe("");
  });

  it("returns 405 for disallowed methods on /audio/*", async () => {
    const { env } = createMockEnv({});
    const res = await worker.fetch(
      new Request("https://example.com/audio/chapter1.mp3", { method: "POST" }),
      env,
    );
    expect(res.status).toBe(405);
    expect(res.headers.get("Allow")).toBe("GET, HEAD");
  });

  it("returns 404 for missing R2 objects, unknown keys, traversal attempts, and invalid encoding", async () => {
    const { env } = createMockEnv({
      "chapter1.mp3": { data: MP3_BYTES, httpEtag: '"etag-1"' },
    });
    const cases = [
      "/audio/chapter2.mp3",
      "/audio/chapter9.mp3",
      "/audio/..%2fchapter1.mp3",
      "/audio/%2e%2e%2fchapter1.mp3",
      "/audio/chapter1.mp3%2f..",
      "/audio/toString",
      "/audio/%E0%A4%A",
    ];
    for (const path of cases) {
      const res = await worker.fetch(new Request(`https://example.com${path}`), env);
      expect(res.status).toBe(404);
    }

    // WHATWG URL normalizes dot-segments with unencoded slashes before fetch; they never reach AUDIO_BUCKET.
    for (const path of ["/audio/../chapter1.mp3", "/audio/%2e%2e/chapter1.mp3"]) {
      const normalized = await worker.fetch(new Request(`https://example.com${path}`), env);
      expect(await normalized.text()).toBe("asset:/chapter1.mp3");
    }
  });

  it("rethrows unrelated R2 errors even when message contains substring 'range'", async () => {
    const bucket = {
      async head(): Promise<R2Object | null> {
        return { key: "chapter1.mp3", size: 10, httpEtag: '"e"' } as unknown as R2Object;
      },
      async get(): Promise<R2ObjectBody | null> {
        throw new Error("storage arrangement failure");
      },
    } as unknown as R2Bucket;
    const assets = {
      async fetch(): Promise<Response> {
        return new Response("ok");
      },
    } as unknown as Fetcher;

    await expect(
      worker.fetch(
        new Request("https://example.com/audio/chapter1.mp3", {
          headers: { Range: "bytes=0-3" },
        }),
        { AUDIO_BUCKET: bucket, ASSETS: assets },
      ),
    ).rejects.toThrow("storage arrangement failure");
  });
});
