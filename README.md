# Bonsai-Image WebGPU: Tiled VAE fix for non-f16 GPUs (Pascal & older)

By **Adrian Ciprian Iancu** · [GitHub](https://github.com/ArtyomITA) · [Hugging Face](https://huggingface.co/adriandj3) · [LinkedIn](https://www.linkedin.com/in/adrian-ciprian-iancu-a2a477391) · [site](https://artyomita.github.io/)

**TL;DR**: [Bonsai-Image 4B](https://huggingface.co/collections/prism-ml/bonsai-image) by [PrismML](https://github.com/PrismML-Eng) is a fantastic 1-bit/ternary diffusion model that runs entirely in the browser via WebGPU. But on GPUs **without `shader-f16`** (NVIDIA Pascal, GTX 10xx, and older, plus various iGPUs), any generation **above 256×256 crashes at the VAE decode stage**. This repo contains a small, surgical patch that fixes it with **tiled VAE decoding**, tested working at 512×512 on a GTX 1080.

![512x512 generated on a GTX 1080 with the tiled VAE patch, no seams](assets/result-512-gtx1080.png)

*512×512, Bonsai-Image 1-bit, GTX 1080 (f32 path), ~35 s total, 4 overlapping VAE tiles, feather-blended, no visible seams.*

> Unofficial community fix. All credit for the model, the runtime and the kernels goes to the PrismML team ([prism-ml on HF](https://huggingface.co/prism-ml), [PrismML-Eng on GitHub](https://github.com/PrismML-Eng)). Runtime and models are Apache-2.0; this patch is Apache-2.0 too.

## The bug

On adapters without the `shader-f16` feature, the runtime falls back to **float32** end-to-end. During VAE decode at 512×512 the conv2d intermediate buffers double in size vs f16 and the total allocation exceeds what the device can serve:

- **Chrome (Dawn, both D3D12 and Vulkan backends)**: device is lost mid-decode →
  `GPUPipelineError: A valid external Instance reference no longer exists.`
- **Firefox (wgpu)**: clean error that identifies the culprit:
  ```
  Uncaptured WebGPU error: Not enough memory left.
  Buffer 'conv-out-conv2d_128_128_512_512_3_1_b_float32_float32_float32_float32_sw' is invalid
  ```

256×256 works (buffers are 4× smaller). Phones with Mali/Adreno work at 512 (they expose `shader-f16`, halving memory). Not TDR, not VRAM totals, not the OS: repro'd with TdrDelay=60, 7.5 GB free VRAM, on both Dawn backends and wgpu.

## The fix

Decode the latent in **overlapping tiles**, each in its own GPU scope (memory is released between tiles), then stitch on the CPU with feathered blending. Latent tile = 32 px (+8 overlap) → decode tiles of ≤384×384 px → buffers stay small. Activates **only** when `!caps().f16 && (latentH > 40 || latentW > 40)`, devices with f16 keep the original fast path, output there is unchanged.

- ~1.4 KB of JS at the VAE call site, no WGSL changes, no new kernels
- CPU roundtrip cost is negligible: latents at 512² are 512 KB; image tiles ~1.7 MB each
- Result on GTX 1080 (f32 path): 512×512 in ~35 s total (30 s transformer, ~5 s tiled VAE), **no visible seams**

See [`tiled-vae-patch.js`](tiled-vae-patch.js) for the readable, commented version of the injected code.

## Apply it

The web runtime ships minified inside the Space bundle, so the patch is applied by string replacement:

```bash
node patch-bundle.js path/to/index-XXXX.js path/to/output.js
```

The script:
1. Finds the unique VAE decode call site (`let{image:O,H:k,W:A}=await this.vae.decode(...)`).
2. Replaces it with the gated tiled implementation.
3. (Optional) Prepends a `fetch` interceptor that redirects `https://huggingface.co/...` to a local `/hf/...` mirror, so repeated local testing doesn't re-download ~3 GB (see `mirror-models.ps1`).

Then serve the patched Space directory with any static server that supports **Range requests** (e.g. `npx http-server`), and open it in a WebGPU-enabled browser.

> Identifiers (`O,k,A,D,_,v,l,c,Vt,Ei`) are tied to the current bundle build (`index-Bf-HmMxp.js`, July 2026). If PrismML rebuilds the bundle, re-locate the call site (search for `.decode(D,_,v`) and adjust, the logic is unchanged.

## Proposed upstream

The proper fix belongs in the runtime itself (tile in GPU memory, or chunk the conv2d workspace when `!f16`). Happy to see this superseded by an official implementation, that's the point of publishing it.

## Benchmarks

Test rig: **NVIDIA GTX 1080 8 GB** (Pascal, compute 6.1, no `shader-f16` → full-f32 path), driver 582.28, Windows 11, Chromium via Playwright with `--enable-unsafe-webgpu`, Bonsai-Image **1-bit** variant, 4 steps, weights served from a local mirror (no network in the timings). Wall-clock measured by an automated harness from GENERATE click to gallery image; the 768 run is also confirmed by the Space's own gen-time readout (96.4 s).

| Resolution | Stock runtime | With this patch | VAE tiles |
|---|---|---|---|
| 256×256 | ✅ ~15 s | ✅ ~15 s (patch inactive ≤320px, path untouched) | 1 (no tiling) |
| 512×512 | ❌ device lost at VAE | ✅ **~35 s**, seamless | 4 |
| 768×768 | ❌ | ✅ **~100 s** (96.4 s per the Space UI), seamless | 9 |

All outputs visually inspected at full size: no visible seams or tile artifacts (feathered 64 px overlap).

## Credits

- **PrismML**, Bonsai models, WebGPU runtime and kernels: [HF](https://huggingface.co/prism-ml) · [GitHub](https://github.com/PrismML-Eng) · [Docs](https://docs.prismml.com)
- FLUX.2 Klein (base model), Black Forest Labs
- Diagnosis made possible by Firefox/wgpu's readable error messages
