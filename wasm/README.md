# picotone-wasm: the picotone decoder in the browser

A WebAssembly build of the picotone decoder. It decodes `.pico` files of both codecs in a dedicated Web Worker
and returns planar `Float32Array`s:

- **HQ** (model `dac44`, 44.1 kHz): the `dac44_vocos` network with the `cx2_dac44` table, at every codebook
  count, with an HQ file's `.picol` enhancement layer when it is given one. At 1 to 5 codebooks the decode also
  runs the low-tier post-filter and the declicker.
- **EnCodec** (`encodec_48khz` stereo, `encodec_24khz` mono), with their `cx2_encodec_*` tables.

Every decode ends in the look-ahead peak limiter. The cx2 range decode, the networks, the post-filter, the
declicker and the limiter are the same Rust code as the command line's (`player::Player`). It ships in three
builds:

| build | toolchain | features | used when |
|---|---|---|---|
| `pkg-mt` (threaded) | nightly, `-Z build-std=std,panic_abort` | `+atomics,+bulk-memory,+mutable-globals,+simd128`, shared memory, `wasm-bindgen-rayon` pool of `navigator.hardwareConcurrency` workers | `self.crossOriginIsolated` is true |
| `pkg-st-fma` (single, relaxed SIMD) | stable | `+simd128,+relaxed-simd`: the matrix products use the fused multiply-add | not isolated, and the browser has relaxed SIMD |
| `pkg-st` (single) | stable | `+simd128` (rayon runs everything on the calling thread) | everywhere else |

The worker picks the build and reports which one it chose and why (`decoder.build.kind`,
`decoder.build.relaxedSimd`, `decoder.build.reason`). `pkg-st-fma` is about 15–20% faster than `pkg-st` on
EnCodec 48 kHz stereo. Its output differs from `pkg-st`'s by float rounding in the network only (both stay above 100 dB
SNR against the native decoder). A browser without relaxed SIMD cannot compile it, so the worker checks first
(`WebAssembly.validate` of a probe module) and falls back to `pkg-st`;
`PicotoneDecoder.create({ relaxedSimd: false })` forces `pkg-st`.

The cx2 decode is integer-only and identical in every build: relaxed SIMD touches only the network's f32
kernels, and the coder's SIMD dispatch (`pulp`) takes its portable path on WebAssembly. The codes are bit-exact
with the native decoder.

## Backends

`PicotoneDecoder.create({ backend })` picks where the networks run. The protocol, `decode`, `play`,
`decodeToAudioBuffer`, `startSample`, `layer` and loops are the same for every backend.

| `backend` | Behaviour |
|---|---|
| `'wasm'` (default) | The WebAssembly worker above. It works on plain HTTP and is the closest to the native decoder. |
| `'webgpu'` | `gpu-worker.js`, a module worker: the networks run on the GPU, the rest in WebAssembly (for EnCodec, the limiter and trimmer are TypeScript ports). It needs a secure context and a hardware adapter; otherwise `create` rejects with code `webgpu-unavailable`. A lost device fails the running and later decodes with code `device-lost`. |
| `'auto'` | Tries the GPU worker and uses the WebAssembly one if that cannot start (no secure context, no `navigator.gpu` in the worker, no adapter, a software adapter, `requestDevice` failing, or no answer within 10 s). |

`'wasm'` is the default; `'webgpu'` and `'auto'` are opt-in. `decoder.build.backend` says which backend runs
and `decoder.build.reason` why.

With `'auto'`, a lost GPU device switches the decoder to WebAssembly for good. It ends the GPU worker, starts the
WebAssembly one, reloads the models that were loaded, and continues each running decode from its first
undelivered sample, so `onChunk`, the result and `play()` go on without a gap or a repeat (112–125 dB around the
switch in the tests). `onBackendChange(build)` is called once with the new build. For this the decoder keeps a
copy of each file and layer while it decodes on the GPU. A continued decode's `stats` come from the
WebAssembly part. A GPU failure that is not a device loss is reported about 100 ms late. The HQ weight file and
the tables are shared by both backends (same URLs, same Cache Storage bucket). The GPU worker always loads
`pkg-st/`, so the switch may also fetch the WebAssembly build the WebAssembly worker picks (`pkg-mt` or
`pkg-st-fma`), and the EnCodec weights if those models are used.

On the GPU backend, HQ runs the Vocos network and post-filter on the GPU and the rest of the player
(cx2, spectrum, declicker, limiter, seeks, `.picol`) in WebAssembly; EnCodec runs on the GPU with its
overlap-add. See [`../web/README.md`](../web/README.md) for the split, the accuracy and the speeds.
`loadModel(name, { dtype })` takes `dtype: 'f16'` for the GPU's EnCodec weights; HQ and the `wasm` backend take
f32 only. `chunkSegments` and `firstChunkSegments` count HQ pages on the GPU backend and have no effect on GPU
EnCodec, which reports progress in seconds.


HQ on the GPU backend also uses helper workers: `cx2-worker.js` range-decodes the file's pages ahead of the GPU
worker, and `render-worker.js` runs each window's synthesis (inverse FFT, overlap-add) per coded channel. Each
runs its own `pkg-st/`, and the output is the same bit for bit with any counts. `create({ hqWorkers: { cx2,
render } })` sets the counts; each defaults to `min(2, max(0, navigator.hardwareConcurrency - 2))`, 0 runs that
stage in the GPU worker itself, and a count that is not a whole number of 0 or more turns only that kind off.

- **Startup.** `create` does not wait for them: the GPU worker answers init, then starts them in the background
  (its children, so they end with it). The cx2 workers load the dac44 tables, checked against
  `cx2-tables.json`'s hashes, while `loadModel("dac44")` loads the weights. A decode uses the kinds that are
  ready when it starts and runs the others in the GPU worker for its whole length. On a 16-thread desktop,
  `create` takes the same time with and without them (73–89 ms against 79–89 ms in the test). The render
  workers are up about 130 ms after `create` and the cx2 workers about 240 ms after, so a decode started right
  after `loadModel` already uses both. Its first chunk (cold) comes after 155–164 ms, against 148–151 ms
  without helpers.
- **Build.** `build.hqWorkers` counts the helpers in use (0 and 0 until they are up) and `build.reason` says
  what is still starting and why fewer than asked run. The GPU worker sends each change, and `decoder.build`
  follows it. A kind that cannot start within 5 s stays off. A cx2 worker that
  crashes or times out while the tables load is stopped, and the others go on. When none loads them, cx2
  runs in the GPU worker until the next `loadModel("dac44")`, which tries again.
- **Damage.** A page a cx2 worker cannot decode goes back to the GPU worker, which decodes it when the decode
  gets there, so the audio before it and the error are those of a decode without helpers. On any planning
  error, every window planned before it is delivered first, with or without helpers.
- **Crashes.** A helper that crashes is terminated. Only the decode it was working for fails (with `a cx2
  worker failed (...)` or `a render worker failed (...)`). The other decodes go on: their pages and renders
  move to the workers left, or to the GPU worker once none is left. Later decodes use what is left.
- **Speed and memory.** With the default two of each on a 16-thread desktop, HQ stereo decodes 28–36% faster
  than with none (alternating, 4 runs: q9 42.5× to 54.3×, q5 46.6× to 63.4×), and the first chunk at q9 comes
  about 14 ms sooner. Seeks and EnCodec are unchanged. Each cx2 worker uses 18.9 MiB of WebAssembly memory (it
  holds the dac44 table), and each render worker 24–29 MiB. `stats.helperMemoryBytes` reports it per decode.

An aborted decode (`signal`, or `dispose()`) rejects at once, with a `PicotoneError` of code `cancelled` (or
`disposed`), for every backend.

## Build

Prerequisites (one-off):

```powershell
rustup target add wasm32-unknown-unknown
rustup +nightly target add wasm32-unknown-unknown
rustup +nightly component add rust-src
cargo install wasm-bindgen-cli --version 0.2.130 --locked   # must equal the crate's wasm-bindgen
cd wasm; npm install                                          # TypeScript + puppeteer-core
```

Then, from `wasm/`:

```powershell
powershell -File build.ps1          # all builds + TS API + model export (or: npm run build)
powershell -File build.ps1 -Only st # just one build (st, fma or mt)
node tools/export-models.mjs        # (re)write www/models/
npm run build:ts                    # only the TS API: ts/*.ts -> www/picotone/*.js, *.d.ts
```

Everything under `www/picotone/` and `www/models/` is build output and is not in git, so a fresh
checkout needs `build.ps1` (or at least `npm install` and `npm run build:ts` plus the wasm builds)
before the site or the tests work.

Every cargo build goes to `wasm/target/{st,st-fma,mt,native}`. Nothing is built in the root `target/`.
`wasm-opt` runs if it is on `PATH`; it is optional.

Output (`www/` is the deployable site):

```
www/index.html, demo.js            demo page
www/picotone/picotone.js (.d.ts)   main-thread API (compiled from ts/picotone.ts)
www/picotone/pico-header.js        the .pico header reader (no worker needed)
www/picotone/protocol.js (.d.ts)   message types
www/picotone/worker.js             the dedicated decoder worker (backend 'wasm')
www/picotone/gpu-worker.js         the module worker of backend 'webgpu' (built by web/tools/build.mjs)
www/picotone/cx2-worker.js, render-worker.js   its HQ helper workers (built by web/tools/build.mjs)
www/picotone/cache.js              the Cache Storage helper both workers share
www/picotone/pkg-st/               single-threaded wasm-bindgen output
www/picotone/pkg-st-fma/           the same with relaxed SIMD
www/picotone/pkg-mt/               threaded wasm-bindgen output (+ rayon worker snippet)
www/models/dac44_vocos.{json,safetensors}         the HQ decoder (63.75 MB, with the post-filter)
www/models/dac44_vocos.NOTICE.txt, .credits.jsonl, DAC-MIT.txt   its notice, training credits and DAC's
                                   licence (must travel with it)
www/models/encodec_{24,48}khz.{json,safetensors}   EnCodec decoder-only weights (63.4 MB, 46.6 MB)
www/models/EnCodec-MIT.txt         the EnCodec weights' licence (must travel with them)
www/models/encodec_{24,48}khz/     the GPU's EnCodec weights (manifest.json, weights-f32.bin, weights-f16.bin,
                                   EnCodec-MIT.txt, which must travel with them); written by web's
                                   `npm run export-weights`; only the webgpu backend loads them. HQ on the GPU
                                   reads dac44_vocos.safetensors above.
www/models/cx2_*.ecxm              the default cx2 table of each model: cx2_dac44 (8.7 MB),
                                   cx2_encodec_48khz_net2_v5 (7.4 MB), cx2_encodec_24khz_v5 (12.5 MB)
www/models/cx2-tables.json         { tables: [{ file, model, hash }] }; the worker loads these
www/_headers                       COOP/COEP for Netlify / Cloudflare Pages
```

To decode files coded with another table, copy the `.ecxm` next to the models and add it to
`cx2-tables.json` (the hash is FNV-1a 64 of the file, as 16 hex digits; `export-models.mjs` computes it).

## Serve and try

```powershell
node serve.mjs                 # http://127.0.0.1:8080/  COOP+COEP on: threaded build
node serve.mjs --no-isolation  # headers off: single-threaded fallback
```

Drop a `.pico` file on the page. It shows the headers and the active build, streams playback (EnCodec stereo starts
after the first segment, HQ after its first page), and offers a WAV download. `?build=single` forces the fallback.

## Test

```powershell
node test/run.mjs            # or: npm test     (add --quick to skip the long files)
```

The test synthesises audio and encodes it to `.pico` with `target\release\picotone.exe` (EnCodec presets, edge
cross-fade, loops, and a stream with no length in its header; HQ mono, left/right, mid/side and parametric
stereo at q1 to q9, a loop and a streamed write), then writes a float reference with
`decode --float`. It decodes every file in headless Chrome with every build (served with and without
isolation), checks SNR ≥ 100 dB against the reference, seeks into five files at 37% and 81% and checks those
decodes against the reference too, and prints speed, time to first audio, underruns, wasm memory and the
loop-seam measurement. `node test/run.mjs --variant webgpu` runs the GPU backend through `gpu-worker.js`
(build it first with `node ../web/tools/build.mjs`) with the HQ and EnCodec cases, seeks, cancels and decodes
that overlap in time, at SNR >= 96 dB; `--variant auto` tests `'auto'` with injected faults (no adapter, device
loss mid-decode, two decodes, a cancel during the switch, loss after the last chunk, a seek, a `.picol` layer,
a loop). `--variant webgpu` also decodes every HQ file, whole and from five starts, with the default helpers
and with none, and requires the outputs to be byte-identical. It also checks the helpers' startup (`create`
as fast with them as without), a damaged page at 90% of four files (the same samples and error either way, the
samples equal to the undamaged file's), a bad count, and the test faults `helper-no-start` and `helper-crash`
(the `fault` option; two decodes at once, one or two workers per kind). `node test/bench.mjs --variants
a=gpu-worker.js,b=gpu-worker.js:0:0` (a label, a worker script, optional `hqWorkers` counts) runs an alternating
A/B of GPU worker variants and prints speed, first chunk, first chunk after a seek and helper memory. The
default run does not touch the GPU. Env: `PICOTONE_EXE`, `PICOTONE_TEST_DIR`, `PICOTONE_TEST_THREADS` (threaded pool size),
`PICOTONE_LISTEN_DIR` (adds two 120 s music clips). `cargo test --release` (with
`CARGO_TARGET_DIR=target/native`) checks natively that the chunked stream, every seek and the codes-only paths
are bit-identical to a whole-file decode.

Measured on a 16-thread desktop in Chrome:

- **HQ**, 30 s stereo: single-threaded about 4.2–4.7× real time, the low end at q1–q5 (post-filter and
  declicker); threaded (16 threads) about 9–12×. First audio after about 0.8 s at q1–q5 and 0.2–0.3 s at q6
  and above. 113–117 dB SNR against the native decoder, seeks included.
- **EnCodec**, 120 s 48 kHz stereo at music12: threaded (8 threads) about 12× real time, single-threaded 6.0×
  with relaxed SIMD and 5.1× without; first audio after 0.2–0.3 s.
- **WebGPU backend**, on an AMD Radeon 780M iGPU in headless Chrome on Windows, f32 (the default dtype; speed
  varies by about 20% between runs): EnCodec 48 kHz stereo, 75 s, 32–41× real time, first chunk 83–89 ms, first
  chunk after a seek to 37% 124–149 ms; HQ stereo 30 s at q5 and q9 with the default helpers 41–63×, first chunk 44–73 ms, after a seek 72–99 ms at q9
  and up to about 230 ms at q5 (with `hqWorkers: { cx2: 0, render: 0 }`: 33–48×, first chunk 62–81 ms, after a
  seek 81–100 ms at q9 and up to about 330 ms at q5); HQ and EnCodec at >= 96 dB (HQ 114.3–117.7 dB, EnCodec
  118.8–126.4 dB; EnCodec f16 58.6–68.7 dB); decodes that overlap in time agree at >= 116.9 dB. The cancel test (20 runs) sees no chunk
  posted after the worker has handled the cancel.

`node test/memory.mjs` prints each network's peak wasm memory: for HQ at q9, 101 MiB stereo and 94 MiB mono
single-threaded, 203 / 159 MiB threaded (see [`INTEGRATION-gaim.md`](INTEGRATION-gaim.md) §5).

## API (TypeScript)

```ts
import { PicotoneDecoder, readPicoHeader, encodeWav } from "./picotone/picotone.js";

const info = readPicoHeader(bytes);          // model, audioLength, tags, bitrateKbps, ...
const decoder = await PicotoneDecoder.create({ baseUrl: "/static/picotone/" });
console.log(decoder.build.kind, decoder.build.reason);
await decoder.loadModel(info.model, { onProgress: (got, total) => {} });   // weights + cx2 tables

// Whole file (chunks also stream to onChunk as they become final):
const audio = await decoder.decode(bytes, { onProgress: (p) => {} });
// audio.sampleRate, audio.channels: Float32Array[] (planar), audio.stats

// From a later sample (a seek); audio.startSample says where it starts:
const tail = await decoder.decode(bytes, { startSample: 48000 * 30 });

// Streaming playback, starting after the first chunk:
const playback = decoder.play(audioContext, bytes, { loop: true });
await playback.started;  // ms to first audio

// Cached effect:
const buffer = await decoder.decodeToAudioBuffer(audioContext, bytes);

// HQ file with its enhancement layer (song.pico + song.picol):
await decoder.loadModel("dac44");                                  // dac44_vocos + cx2_dac44
const hq = await decoder.decode(pico, { layer: picol });
// hq.stats.layered: whether the layer was used; hq.stats.layerError: why not (the base then plays alone)
```

`layer` (an `ArrayBuffer` or view of the `.picol` file) is taken by `decode`, `play` and `decodeToAudioBuffer`.
With it the decode is the combined stream's, sample for sample as a one-file encode of all the codebooks. To
upgrade a playing file once its layer arrives, stop it and play again with `layer` and `startSample` at the
current position.

All URLs (worker, the builds, models, tables) derive from `baseUrl`; `modelsUrl` and `workerUrl` override them.
Model files and tables are cached in Cache Storage (`cacheName`, default `picotone-models-v1`) when the context
is secure, and left to the HTTP cache otherwise.

For other decoders (the WebGPU one), the module also exports `readCodes(bytes, tables)` and
`CodePages(bytes, tables, startSample)` (one Ogg page at a time, from a seek's first page): the cx2 decode without
the network. The WebGPU decoder also uses the split-player exports `HqNet` and `HqSplitStream`, where the
library plans windows of frames and the GPU runs the network, and its helpers use `HqPages` (one page's codes,
for `HqSplitStream.supplyPage`) and `HqRender` (one channel's synthesis, for `HqSplitStream.pushSignals`).

### EnCodec streaming and overlap-add

The 48 kHz model codes 1 s segments `stride` apart (0.933 s at the presets' 44800) and cross-fades the overlaps.
The segments of a chunk are decoded together with `Encodec::decode_segments` (the LSTM advances them as one
batch, so a larger chunk costs less per segment; the threaded build also shares their convolutions) and pushed
in order into `Encodec::overlap_add()`, which returns only the samples no later segment can change. The 24 kHz
model is causal and unsegmented: its codes go through `Encodec::stream_decoder` one second of latent frames at a
time, carrying the convolution and LSTM state between pushes. Both are bit-identical to a whole-file decode (see
the native test), nothing is decoded twice, and memory depends on the chunk size, not the file length. Pages are
range-decoded only when the network needs their codes.

Chunks are 1 unit first, then 2, 4, …, up to `chunkSegments` (default 16 threaded, 8 single-threaded). A unit is
one segment (48 kHz), one second of frames (24 kHz) or one HQ page.

### EnCodec seeking

`decode(bytes, { startSample })` and `play()` after a seek start at the last segment whose start is at or before
the wanted sample and that no earlier segment overlaps there, with a fresh overlap-add, then trim to the exact
sample, so the result equals the same samples of a whole-file decode. Files of the causal 24 kHz model and
loops decode from the start and drop the samples before `startSample`.

### Loops

`play(ctx, bytes, { loop: true })` streams the file once, then hands over to a looping `AudioBufferSourceNode`
with sample-accurate timing. Encode loops with `picotone encode loop.wav loop.pico --preset music6 --loop`; no
padding and no loop points are needed. `--loop` codes the loop with 150 ms of its own end before it and 50 ms of
its start after it, and records the pre-skip, the end trim and the loop flag in the header. The decoder drops
those samples, so the decoded length equals the original, and folds the coded pre-roll into the last 100 ms, so
the last sample runs into the first. A file encoded without `--loop` still clicks slightly at the seam, because
EnCodec's first and last few ms are not faithful.

### Header fields

`readPicoHeader()` and the stream's getters expose: `model`, `audioLength` (always the trimmed length),
`codedLength`, `numCodebooks`, `stride`, `crossfade` (0 triangle, 1 edge-avoiding), `preSkip`, `endTrim`,
`loop`, `tableHash`, `pageLength`, `tags` and `outputGainDb`. HQ files (`model: "dac44"`) also give `layout`
(`mono`, `lr`, `ms` or `parametric`), `codebooks` (the codebooks per frame of each coded channel) and
`codebookHash` (the DAC codebooks the codes index); for EnCodec files `layout` and `codebookHash` are null. See
[`../FORMAT.md`](../FORMAT.md).

### HQ decoding

HQ pages are 80 frames (0.93 s). A seek decodes from a few frames before the wanted sample, plus the limiter's look-back
and, at q1–q5, the declicker's, so the result equals the same samples of a whole decode. The
declicker reads up to 2 s ahead of a sample; in a file's first 2 s it reads only as far as the file has gone,
so first audio at q1–q5 comes after about 0.8 s. HQ loops decode from the start.

## GitHub Pages (no custom headers)

GitHub Pages cannot send COOP/COEP. Either accept the single-threaded fallback (it works out of the box), or add
[coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker). Copy `coi-serviceworker.js` next to
`index.html` and load it first:

```html
<script src="coi-serviceworker.js"></script>
```

On first visit it registers a service worker that re-serves every response with COOP/COEP, then reloads the
page once. After that the page is cross-origin isolated and the threaded build is used. It needs a secure
context (HTTPS, which Pages provides), and the first load always runs without isolation.

## Requirements and limitations

- Browsers need WebAssembly SIMD (Chrome 91+, Firefox 89+, Safari 16.4+). The threaded build also needs
  cross-origin isolation, which only works in a **secure context**: HTTPS or `localhost`. Plain
  `http://<lan-ip>` always gets the single-threaded build.
- A file decodes only with the exact cx2 table it was coded with; the worker says which hash is missing.
- A loaded model or table stays in wasm memory for the worker's lifetime (streams borrow them across calls).
  `Decoder.free()` does not release the weights. The worker loads each model once, and
  `PicotoneDecoder.dispose()` terminates it.
- Decoder-only weights hold every codebook (any bandwidth). Files for a single bandwidth could drop the higher
  codebooks; the library supports that (`LoadOptions::codebooks`), but the exporter and bindings do not use it yet.
- The output gain field is read but not applied.
- `wasm-bindgen-rayon`'s no-bundler helper uses wasm-bindgen's deprecated positional init, so each pool worker
  logs one "deprecated parameters" warning. It is harmless.
