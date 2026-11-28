# picotone-webgpu: the WebGPU decoder

Decodes `.pico` files in the browser: HQ (`dac44`, 44.1 kHz, every layout and codebook count, with `.picol`
layers) and EnCodec (24 kHz mono, 48 kHz stereo). Both can start at any sample (`startSample`). The cx2 range
decode runs in WebAssembly, in the same Rust code as the command line (so the codes are bit-exact), one Ogg page
at a time. The networks are ports of the Rust decoder in `../src`, and the parity tests check them against the
exe.

The work splits between the GPU and WebAssembly:

- **HQ:** the GPU runs the Vocos network up to the head's raw output, and the low-tier post-filter up to its raw
  gain output. Everything else is the same Rust code as the command line, in WebAssembly: cx2, the quantiser
  lookup, the spectrum (`polar`, the gain `exp(tanh(o))`), the inverse FFT with window and overlap-add,
  mid/side and parametric stereo, the trimmer, the declicker, the limiter, `.picol` layers and all the seek
  arithmetic. The GPU only does matrix products, layer norms and GELU, so every thresholded or stateful step is
  the native code.
- **EnCodec:** the whole network runs on the GPU, with overlap-add; the trimmer and the limiter are TypeScript
  ports (`src/trim.ts`, `src/limit.ts`).

HQ reads the same `dac44_vocos.safetensors` as the WebAssembly decoder and folds its layer norms and scales at
load, so there is no second HQ weight file. `PicotoneDecoder` in `../wasm` runs these engines in a dedicated
module worker (`gpu-worker.js`) when it is created with `backend: 'webgpu'` or `'auto'`; see
[`../wasm/README.md`](../wasm/README.md). The engines also run on the main thread, as the demo and the parity
page use them. `new HqHelpers(counts, baseUrl)` with `launch()` starts the HQ helper workers in the background
(cx2 pages, synthesis; scripts and `pkg-st/` under `baseUrl`), `useTables(modelsUrl, cacheName)` gives the cx2
workers their tables, and `settled()` resolves once nothing is starting. With `HqWebGpu.helpers` set, each
decode uses the kinds that are up when it starts; the output is the same bit for bit.

## Build and run

```
npm install
npm run export-weights   # wasm/www/models/encodec_{24,48}khz/: the GPU weights and EnCodec-MIT.txt
npm run build            # tsc --noEmit, then public/build/ (demo, parity page, kernel page), dist/picotone-webgpu.js
                         # (library), dist/gpu-worker.js and its HQ helpers dist/cx2-worker.js and
                         # dist/render-worker.js (all three copied to ../wasm/www/picotone/)
npm run serve            # serves http://127.0.0.1:8080/ (the demo is index.html)
npm run test:parity      # makes the references with the exe, then checks SNR and speed in headless Chrome
```

`npm run test:parity` runs 67 results (HQ and EnCodec, whole decodes and seeks). Its gates, against
`picotone decode --float`:

- f32 results must reach 96 dB SNR; f16 is printed, not gated.
- A seek must equal the same page's whole decode. A seek of under 4096 samples must be bit-identical to it, with
  no larger max error, and its SNR is printed, not gated.
- One sensitive window (`ravel_bolero_fast_q3` at 0.81 N) is gated at 80 dB plus bit-identity to the GPU's own
  decode from 0: native, WebAssembly and GPU all disagree on one 0.1 s block there, and WebAssembly reaches
  73.0 dB.

The wasm suite
tests the GPU through the worker: from `../wasm`, `node test/run.mjs --variant webgpu` (all gates) and
`--variant auto` (injected GPU faults and the switch to WebAssembly). Run them through
`node tools/lock.mjs --timeout-min <N> -- <command>`, which allows one GPU or cargo run at a time.

`npm run build` does not need the WebAssembly build, but `npm run serve` and `npm run test:parity` load the single-threaded one at run time (`wasm/www/picotone/pkg-st/`). Make it with
`powershell -File ../wasm/build.ps1 -Only st -SkipModels` if it is missing.

`export-weights` writes, under `wasm/www/models/`:

```
encodec_{24,48}khz/{manifest.json,weights-f32.bin,weights-f16.bin,EnCodec-MIT.txt}   (EnCodec-MIT.txt must travel with the weights)
```

The cx2 tables, `cx2-tables.json` and the WebAssembly module (`wasm/www/picotone/pkg-st/`) come from the wasm
build (`wasm/build.ps1`); `npm run serve` mounts them at `/models/` and `/picotone/`.

Each `manifest.json` has `"format": "picotone-webgpu-weights"`. The loader refuses any other format.

`test:parity` and `make-refs` read `PICOTONE_TEST_DIR` (where the test audio goes; default
`%TEMP%/picotone-web-test`), `PICOTONE_EXE` (the path to `picotone.exe`) and `PICOTONE_LISTEN_DIR` (adds two
120 s music clips).

`node tools/profile.mjs <case>` prints the GPU time for each kernel.

## Library use

```ts
import { loadDecoder, isWebGpuAvailable, parseHeader } from './dist/picotone-webgpu.js';

const gpu = isWebGpuAvailable();          // cheap, synchronous; { available, reason }
if (!gpu.available) useWasmFallback(gpu.reason);

const header = parseHeader(bytes);        // header.model: 'dac44' | 'encodec_24khz' | 'encodec_48khz'; no WebAssembly needed
const model = await loadDecoder({ model: header.model, modelsUrl: '/static/picotone/models/', wasmUrl: '/static/picotone/picotone/pkg-st/', dtype: 'f32' });
const out = await model.decode(bytes, {
  startSample: 0,                                               // optional: first playable sample to return (a seek)
  layer: picol,                                                 // optional: an HQ file's .picol bytes
  onChunk: (c) => schedule(c.channels, c.offset, c.sampleRate), // optional streaming
});
// out.sampleRate, out.channels: Float32Array[] (planar), out.startSample
```

- `modelsUrl` is the folder that holds the `<model>/manifest.json` folders, `cx2-tables.json` and the tables;
  `wasmUrl` is the folder of the WebAssembly module (`pkg-st/`). The module and the tables load once per page and
  are shared by both models.
- Pass `collect: false` to stream only, so the full PCM is not kept.
- Pass `signal` to abort a decode.
- WebGPU needs a secure context (HTTPS or localhost). On LAN clients over plain HTTP, `isWebGpuAvailable()`
  returns false and says why.
- Files carry their segment stride and cross-fade in the header (the presets use stride 44800). Strides from
  half a segment (24000) to a whole one (48000) are accepted.
- Files from `picotone encode --loop` carry a pre-skip, an end trim and the loop flag. `decode()` drops the
  pre-skip and end trim, so `out.length` is the original length and chunk offsets count trimmed samples. It also
  folds the coded pre-roll into the last 100 ms, so the last sample runs into the first. `out.loop` is then
  true, and `play(ctx, out)` loops the whole buffer with no click and no loop points
  (`AudioBufferSourceNode.loop = true`). Do not pad loops by hand.
- Every decode ends in the look-ahead peak limiter (HQ: the library's own, in WebAssembly; EnCodec: `src/limit.ts`,
  a port of `limiter::Limiter` with the same f32 arithmetic): it lowers the gain smoothly around any sample the network puts over full
  scale, and leaves the rest unchanged.
- A file decodes only with the exact cx2 table it was coded with; `PicoError` names the missing hash.
- **Seeking:** `decode(bytes, { startSample })` returns the file from that playable sample, `length - startSample`
  samples, with chunk offsets counting from the file's start. A seek is a new decode, as in the WebAssembly
  decoder: abort the running one with `signal`, then decode again. The result equals the same samples of a whole
  decode in the same browser (HQ seeks are bit-identical to it) and the native decoder's to the SNR below.
  HQ starts a few frames before the sample, plus the limiter's look-back and, at q1-q5, the declicker's, by the
  same arithmetic as the native player (it runs in WebAssembly). EnCodec 48 kHz restarts at the last segment no earlier segment
  overlaps, with a fresh overlap-add, then trims to the sample; the 24 kHz model and loops decode from the start
  and drop the samples before it.
- **Layers:** `layer` takes the `.picol` bytes of an HQ file. A layer that does not fit is dropped: the base
  decodes alone and `stats.layerError` says why.
- **Concurrency:** decodes running at once on one engine interleave window by window (HQ) or batch by batch
  (EnCodec), each with its own state.
- **HQ accuracy:** the tests check HQ against the native decoder at q1 to q9; one `ravel_bolero_fast_q3` window
  (0.1 s at 783.3 s) is a cancellation spot where the native, WebAssembly and GPU decoders all differ, and the
  test accepts the GPU decode of it at 81.2 dB (the shipping WebAssembly decoder: 73.0 dB).
- The library builds under `strict`, `noUncheckedIndexedAccess`, `exactOptionalPropertyTypes`,
  `verbatimModuleSyntax`, `isolatedModules` and `noUnusedLocals`.
- A consumer whose tsconfig sets `types` also needs `@webgpu/types`. The source has a triple-slash reference to it.

## Speed

All figures are from one machine: an AMD Radeon 780M iGPU in headless Chrome on Windows, f32 weights (the
default; the worker loads f32 unless `dtype: 'f16'` is passed). Speed varies by about 20% between runs, so the
figures are ranges.

| Case | Result |
|---|---|
| HQ, stereo 30 s at q5 and q9, through the worker (default helpers: 2 cx2, 2 render) | 41–63× real time |
| HQ first chunk at the file start / after a seek (default helpers) | 44–73 ms / 72–99 ms at q9, up to about 230 ms at q5 |
| HQ through the worker with no helpers (`hqWorkers: { cx2: 0, render: 0 }`) | 33–48×; first chunk 62–81 ms / 81–100 ms at q9, up to about 330 ms at q5 |
| EnCodec 48 kHz stereo, 75 s, through the worker | 32–41× real time |
| EnCodec first chunk / first chunk after a seek to 37% | 83–89 ms / 124–149 ms |
| HQ engine on the main thread (parity page) | 40–45× real time; first audio 21–117 ms at the start, 84–288 ms after a seek |
| HQ network for a 722-row stereo window (kernel test) | about 65–70 ms |

Only the first page is range-decoded before the GPU starts. `npm run test:parity -- --hq-workers 0,0` runs
the parity page without helpers (the default is the GPU worker's). `npm run test:parity` prints the speeds and first
audio of every case. Loading the HQ engine takes about 500 ms.

Accuracy against the native decoder (SNR, f32 weights; EnCodec f16 gives 58.6–68.7 dB): HQ whole decodes
114.3–117.7 dB, EnCodec 118.8–126.4 dB; the HQ
head's raw output 124–128 dB and the post-filter's raw gains 115–120 dB. The 96 dB gate sits under one 16-bit
step.

## Memory bounds

- **24 kHz files:** decoded as one causal stream in chunks of 375 frames (5 s); the first chunk is 75 frames.
  - Each layer carries its history rows across chunks, along with the LSTM state.
  - GPU memory is fixed per chunk, whatever the file length.
- **48 kHz files:** split into 1 s segments, decoded in batches of up to 4 (the first batch is 1 segment, for a
  quick start).
  - Overlap-add runs on the GPU, and the overlap tail carries from batch to batch.
- **Readback:** uses a two-deep staging ring.
- **HQ:** windows of frames are range-decoded, run on the GPU and read back one after another. The engine holds
  114 MB on the GPU plus 18 MB per staging buffer.
- **GPU totals:** about 91 MB for 24 kHz and 161 MB for 48 kHz in f32 (87 / 157 MB in f16).
- **cx2:** pages are range-decoded as the GPU needs them, so the codes held are about one batch.

## Weights

| model | f32 | f16 |
|---|---|---|
| encodec_24khz | 46.5 MB | 23.2 MB |
| encodec_48khz | 38.1 MB | 19.0 MB |

HQ (`dac44`) has f32 only: it reads `dac44_vocos.safetensors` (63.75 MB, with the post-filter) from
`wasm/www/models/`, the file the WebAssembly decoder uses, with its `DAC-MIT.txt` and notice, which must travel
with it. `export-weights` does not write it.

For EnCodec, f16 is 58.6–68.7 dB SNR against the exe, and f32 is about 120 dB. f16 also runs the LSTM from packed halves,
which is about 1.4–1.7× faster. The cx2 module adds about 0.7 MB (it also holds the CPU network, unused here),
and the tables 7.4 MB (48 kHz) and 12.5 MB (24 kHz).
