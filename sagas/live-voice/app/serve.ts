const root = import.meta.dir;
const MAX_NATIVE_STEP_BYTES = 16 * 1024;
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "[::1]"]);

function parseLoopbackUrl(raw: string): string {
  const url = new URL(raw);
  if (url.protocol !== "http:" || !LOOPBACK_HOSTS.has(url.hostname)) {
    throw new Error(`--native-url must use http:// on loopback (127.0.0.1/localhost), got ${raw}`);
  }
  return url.origin;
}

function parseCli(argv: string[]): { port: number; nativeOrigin: string | null } {
  let port = 4196;
  let nativeRaw = process.env.LIVE_VOICE_NATIVE_URL?.trim() || "";
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === "--native-url" && argv[i + 1]) nativeRaw = argv[++i]!;
    else if (/^\d+$/.test(arg)) port = Number(arg);
  }
  return {
    port,
    nativeOrigin: nativeRaw ? parseLoopbackUrl(nativeRaw) : null,
  };
}

const cli = parseCli(process.argv.slice(2));
const build = await Bun.build({
  entrypoints: ["bench", "duplex-worklet", "native-audio", "native-call-ui", "native-call-worker"]
    .map(name => root + "/" + name + ".ts"),
  target: "browser",
});
if (!build.success) throw new Error(build.logs.join("\n"));

const assets = new Map(build.outputs.map((output) => ["/" + output.path.split("/").pop(), output]));
const jsonHeaders = { "content-type": "application/json", "cache-control": "no-store" };

const server = Bun.serve({
  hostname: "127.0.0.1",
  port: cli.port,
  async fetch(request) {
    const path = new URL(request.url).pathname;
    if (path === "/native-duplex/status") {
      if (request.method !== "GET") return new Response("Method not allowed", { status: 405 });
      if (!cli.nativeOrigin) {
        return new Response(
          JSON.stringify({ configured: false, ready: false, rate: 24000, row_samples: 1920, mimi_loaded: false }),
          { status: 200, headers: jsonHeaders },
        );
      }
      try {
        return await fetch(`${cli.nativeOrigin}/status`, { cache: "no-store", redirect: "error", signal: request.signal });
      } catch {
        return new Response(
          JSON.stringify({
            configured: true,
            ready: false,
            rate: 24000,
            row_samples: 1920,
            mimi_loaded: false,
            error: "Native duplex worker unavailable",
          }),
          { status: 200, headers: jsonHeaders },
        );
      }
    }
    if (path === "/native-duplex/reset") {
      if (request.method !== "POST") return new Response("Method not allowed", { status: 405 });
      if (!cli.nativeOrigin) {
        return new Response(JSON.stringify({ ok: false, error: "Native duplex worker not configured" }), { status: 503, headers: jsonHeaders });
      }
      try {
        return await fetch(`${cli.nativeOrigin}/reset`, { method: "POST", redirect: "error", signal: request.signal });
      } catch {
        return new Response(JSON.stringify({ ok: false, error: "Native duplex worker unavailable" }), { status: 502, headers: jsonHeaders });
      }
    }
    if (path === "/native-duplex/step") {
      if (request.method !== "POST") return new Response("Method not allowed", { status: 405 });
      if (!cli.nativeOrigin) {
        return new Response(JSON.stringify({ ok: false, error: "Native duplex worker not configured" }), { status: 503, headers: jsonHeaders });
      }
      if (request.headers.get("content-type")?.split(";", 1)[0].trim().toLowerCase() !== "application/json") {
        return new Response("Expected application/json", { status: 415 });
      }
      const contentLen = Number(request.headers.get("content-length") ?? "0");
      if (Number.isFinite(contentLen) && contentLen > MAX_NATIVE_STEP_BYTES) {
        return new Response("Payload too large", { status: 413 });
      }
      const rawBuf = new Uint8Array(await request.arrayBuffer());
      if (rawBuf.byteLength > MAX_NATIVE_STEP_BYTES) {
        return new Response("Payload too large", { status: 413 });
      }
      try {
        return await fetch(`${cli.nativeOrigin}/step`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: rawBuf,
          redirect: "error",
          signal: request.signal,
        });
      } catch {
        return new Response(JSON.stringify({ ok: false, error: "Native duplex worker unavailable" }), { status: 502, headers: jsonHeaders });
      }
    }
    if (path === "/inkling") {
      if (request.method !== "POST") return new Response("Method not allowed", { status: 405 });
      if (request.headers.get("content-type")?.split(";", 1)[0].trim().toLowerCase() !== "application/json") {
        return new Response("Expected application/json", { status: 415 });
      }
      try {
        return await fetch("http://inkling.local/v1/chat/completions", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: request.body,
          signal: request.signal,
        });
      } catch {
        return new Response("Local Inkling unavailable", { status: 502 });
      }
    }
    if (path === "/") return new Response(Bun.file(root + "/index.html"));
    if (path === "/call.html") return new Response(Bun.file(root + path));
    if (path === "/voice-manifest.json") {
      const file = Bun.file(root + path);
      if (await file.exists()) return new Response(file, { headers: jsonHeaders });
    }
    const asset = assets.get(path);
    return asset ? new Response(asset) : new Response("Not found", { status: 404 });
  },
});
console.log(`Voice bench listening on port ${server.port}`);
