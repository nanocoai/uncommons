const root = import.meta.dir;
const build = await Bun.build({
  entrypoints: [root + "/bench.ts", root + "/duplex-worklet.ts"],
  target: "browser",
});
if (!build.success) throw new Error(build.logs.join("\n"));

const assets = new Map(build.outputs.map((output) => ["/" + output.path.split("/").pop(), output]));
const server = Bun.serve({
  hostname: "127.0.0.1",
  port: Number(process.argv[2] ?? 4196),
  async fetch(request) {
    const path = new URL(request.url).pathname;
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
    const asset = assets.get(path);
    return asset ? new Response(asset) : new Response("Not found", { status: 404 });
  },
});
console.log(`Voice bench listening on port ${server.port}`);
