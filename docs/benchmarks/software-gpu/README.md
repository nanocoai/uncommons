# Check the engine's shaders without a GPU

Runs the lab's real WebGPU shaders on the CPU, inside a guest, with nobody's GPU involved. It uses Chrome's own WebGPU code (Dawn) on Mesa's CPU renderer, and a made-up 36 MiB Inkling 2 pack that the real 16 GB engine loads unchanged.

**Use it to** show that a change gives the same tokens and logits as the live engine, or to catch a shader that does not compile. Out-of-bounds writes are silently dropped here, as in a browser.

**It cannot tell you** anything about speed, memory pressure, or how an Apple or Windows GPU rounds. Compare two versions with each other, never with numbers from a real GPU. The made-up model's replies mean nothing.

```bash
bash docs/benchmarks/software-gpu/setup.sh          # once, about 15 s: 210 MB in ~/.cache/software-gpu, installs nothing
. ~/.cache/software-gpu/env.sh
commons-dev checkout <live sha> /path/to/base --paths inference
bun docs/benchmarks/software-gpu/compare-engines.ts /path/to/base /path/to/patched 20   # 20 of 32 experts on the GPU
bun docs/benchmarks/software-gpu/compare-engines.ts /path/to/base /path/to/patched 32 '{"moeFormat":"cptc"}'   # the 8–16 GB default's expert format
```

The comparison takes 15 to 20 minutes in a guest. Nearly all of that is the CPU running the kernels; compiling takes seconds, so two comparisons at once each take about twice as long. It exits with an error if any token or logit differs. With fewer than 32 experts, even layers prewarm experts 29 to 31 and odd layers do not, so one run covers both ways the loader fills a layer. Setup needs Debian 13 on arm64 and 260 MB of free disk while it unpacks; delete the folder when you are done.

| File | What it does |
|---|---|
| `setup.sh` | Downloads Debian's packages and the npm package `webgpu` 0.6.2 (checksum pinned) and unpacks them into one folder |
| `software-gpu.ts` | `openSoftwareGpu()`: a device, and the list of GPU errors. Throws on any adapter that is not the CPU renderer |
| `tiny-pack.ts` | `makeTinyPack()`: the made-up pack, with the same 24 layers, loop and number formats as `16gb-q25-v1`, or as `8gb-cptc-v1` with `makeTinyPack(1, "cptc")` (that pack's own codebook) |
| `compare-engines.ts` | Two prompts, two replies and one last step on both versions, compared bit for bit |

## Traps

- **Always source `env.sh`.** The guest also has a Vulkan driver that passes through to the owner's real GPU. `env.sh` allows only the CPU driver.
- **Stay on Mesa 25.0.7, the version `setup.sh` downloads from Debian 13.** Version 26.1.6 from Debian's backports crashed on prompt chunks of 64 to 127 tokens.
- **Run at most two comparisons at once on 4 CPUs.** The CPU renderer starts its own threads, and three comparisons pushed the load to 12.
- **Many kernels run their fallback here, not the version Macs run.** Kernels that pick their subgroup version through `navigator.gpu` (bun has none) or need 32-lane subgroups (this renderer has 4) take the fallback. A change that touches only those subgroup versions needs a real GPU.
- **Keep the object from `dawn.create()` alive.** Dawn keeps using it, and the process crashes at a random later point if it is garbage-collected. `openSoftwareGpu()` does this for you.
- **Nonzero-offset typed-array views in `queue.writeBuffer`.** On Bun 1.2.15 + Dawn (`webgpu@0.6.2`), `queue.writeBuffer(dst, 0, view)` ignores `view.byteOffset` (and subview bounds) and silently reads from offset `0` of the backing `ArrayBuffer`. `openSoftwareGpu()` wraps `device.queue.writeBuffer` automatically; scripts that call `dawn.node` directly (or run on an older commit) should pass `(new Uint8Array(view.buffer), view.byteOffset, view.byteLength)` or `Uint8Array.from(view)`.
