# picotone

Small, seekable, gapless music and sound files for the web, in pure safe Rust. picotone's default **HQ** codec
codes 44.1 kHz audio as DAC 44 kHz codes (its own STFT encoder and Vocos decoder, 1 to 16 codebooks per
channel); Meta's **EnCodec** (48 kHz stereo, 24 kHz mono) is the fast path (`--fast`): it encodes much faster than HQ. Both code their output with **cx2**
(a small integer predictive model and a range coder, lossless on the codes) and store it in **`.pico`** files:
Ogg pages that each decode on their own. Decoders run natively and in the browser (WebAssembly, and WebGPU
for both codecs).

It was built to store music loops and sound effects for a local web game, so it is tuned for music that plays
in a browser, starts quickly and loops without a click.

> For the design and the measurements, read the **[white paper](WHITEPAPER.md)**. The file format is
> specified in **[FORMAT.md](FORMAT.md)**.

## What you get

| Part | Folder | What it does |
|---|---|---|
| `picotone` command and library | `src/` | Encode any audio file to `.pico`, decode it to WAV, show what a file holds |
| cx2 entropy coder | `src/cx2/` | Range-codes the codes with a predictive model (part of the library) |
| cx2 tables | `models/` | The fitted `.ecxm` tables the coder reads |
| WebAssembly decoder | `wasm/` | Decodes HQ and EnCodec files in a Web Worker on the CPU. Works everywhere, threaded when the page allows it |
| WebGPU decoder | `web/` | Decodes HQ and EnCodec files in the browser: the networks on the GPU, the rest in WebAssembly |
| C library | `ffi/` | A static library with a C interface: the streaming player and the encoder |
| foobar2000 component | `foobar/` | `foo_input_pico`, a foobar2000 input component that plays `.pico` files |
| FFmpeg glue | `ffmpeg/` | A `libpicotone` demuxer and muxer for FFmpeg 8.1, and a build script |
| Table and network tooling | `tools/`, `train/` | Python scripts that fit and check the tables, train the networks (`train/hq/`) and export the weights |

The table and training tooling lives at the top level (`tools/`, `train/`) rather than inside the crate: it is
Python, it is only needed to make new tables and weights, and it drives the `picotone dev` commands.

## Quick start

The model weights are stored with [Git LFS](https://git-lfs.com). Install it before cloning, or fetch them
afterwards:

```powershell
git lfs install
git clone https://github.com/rbroderi/picotone.git
cd picotone
git lfs pull          # only needed if LFS was installed after cloning
```

Build (Rust 1.88 or newer):

```powershell
cargo build --release
```

The weights are in `weights/`:

- HQ: `dac44_stftenc` (picotone's STFT encoder, which makes DAC's latent), `dac44_quantizer` (DAC 44 kHz's
  quantiser and picotone's 7 extra codebooks) and `dac44_vocos` (picotone's Vocos decoder), each a
  `.json` and `.safetensors` with a `.NOTICE.txt` and `.credits.jsonl` (training-data licences and credits);
  DAC's licence is `weights/DAC-MIT.txt`.
- EnCodec: `encodec_24khz` and `encodec_48khz` (`.json` and `.safetensors`), with Meta's licence notice in
  `weights/EnCodec-MIT.txt`.

To use another folder, point `--weights` or `PICOTONE_WEIGHTS` at it. The cx2 tables are read from `models/` (or `--tables` / `PICOTONE_TABLES`).

Encode with the HQ codec (the default: 44.1 kHz, about 6 kbps per channel at its default 9 codebooks, up to about 10.6 kbps at `--codebooks 16`), or with
EnCodec (`--fast`, or a preset):

```powershell
target\release\picotone encode song.flac song.pico
target\release\picotone encode song.flac song.pico --preset music24
target\release\picotone decode song.pico song.wav
target\release\picotone info song.pico
```

Both browser decoders (`wasm/`, WebAssembly, and `web/`, WebGPU) play HQ and EnCodec files and can seek.

An HQ file can be split into a small base that plays on its own and an enhancement layer (`.picol`) with the
rest of the same encode's codebooks; with both it decodes exactly as a one-file encode of all of them:

```powershell
target\release\picotone encode song.flac song.pico --codebooks 5 --layer-codebooks 16
target\release\picotone decode song.pico song.wav      # uses song.picol when it is there; --no-layer skips it
```

The two parts cost 1-3% more than one file of all the codebooks. See [FORMAT.md](FORMAT.md#enhancement-layers-picol-hq-only).

The same encode can also write standalone lower-quality copies, cut from its codes, with no second pass through
the encoder network:

```powershell
target\release\picotone encode song.flac song.pico --codebooks 9 --layer-codebooks 16 --split-codebooks 3,5
# song.pico (q9), song.picol (to q16), song_q3.pico and song_q5.pico
```

Each `song_qN.pico` plays on its own and is byte for byte what `--codebooks N` with the same stereo layout would
write (the layout and tags are the main file's).

A base and its layer can be merged into one file of all their codebooks, and one file split into a smaller base
and the layer that restores the rest. Both work on the codes, with no audio decode or encode, and give byte for
byte what the matching encode writes:

```powershell
target\release\picotone merge song.pico song_q16.pico                    # song.pico (q9) + song.picol (to q16) -> q16
target\release\picotone split-layer song_q16.pico song.pico --codebooks 9  # -> song.pico (q9) + song.picol (to q16)
```

`merge` takes the layer next to the base (`--layer` names another). A parametric stereo base's layer codes
mid/side, so its merge is mid/side; `split-layer` refuses parametric files, which hold only the mid's codes.

Encode a seamless loop, so the end joins the start with no click:

```powershell
target\release\picotone encode loop.wav loop.pico --preset music12 --loop --tag TITLE=Theme
```

Input can be WAV, FLAC, MP3, Ogg, M4A and most other common formats. It is resampled and up- or down-mixed
to the model automatically.

## Choosing a setting

| Setting | Codebooks | Before cx2 | Typical file | Use it for |
|---|---|---|---|---|
| (none: HQ) | 9 per channel | 7.75 kbps per channel | about 6.1 kbps per channel | 44.1 kHz music and effects, the default |
| `--codebooks N` (HQ) | 1–16 per channel | 0.86 kbps each | 0.6 (q1), 1.8 (q3), 3.9 (q6), 8.1 (q12), 10.6 (q16) kbps per channel | A lower or higher HQ rate |
| `--preset music24` | 15 | 24.1 kbps | about 17.5 kbps | EnCodec 48 kHz stereo music |
| `--preset music12` | 8 | 12.9 kbps | about 8 kbps | EnCodec, where size matters more |
| `--preset music6` | 4 | 6.4 kbps | about 3.2–4 kbps | EnCodec ambience, long beds; clearly lower quality |
| `--fast --channel-format mono -b 6` | 8 | 6 kbps | | Speech and sound effects (EnCodec 24 kHz mono) |

"Typical file" is the whole `.pico` file, headers and Ogg framing included (HQ: the 23 test clips; EnCodec: two
120 s music clips).

The EnCodec music presets use a longer segment overlap than EnCodec's own (stride 44800, where EnCodec's is 47520), which
removes stock EnCodec's faint once-a-second "beat", and an 8-wide beam search in the quantiser, which gives
slightly better quality at no decode cost.

### Encoder options

| Option | Default | Meaning |
|---|---|---|
| `--fast` | off | EnCodec, not HQ: `encodec-24k` for mono, `encodec-48k` for stereo |
| `--model` | HQ | The exact model: `hq`, `encodec-48k` or `encodec-24k`; overrides `--fast` and presets |
| `--channel-format` | `auto` | `auto` (follow the input), `mono` or `stereo`. With HQ, `auto` codes a stereo input whose side is over 40 dB under its mid as mono. A model that can't give the format is an error |
| `--stereo` | `pick` | HQ only: `lr`, `ms` (mid/side), `parametric`, or `pick` the better on sampled excerpts |
| `--codebooks` | HQ: 9; EnCodec: from `-b` | Codebooks per frame (HQ: per channel, 1–16, 0.86 kbps each before cx2) |
| `--side-codebooks` | `--codebooks` | HQ mid/side: codebooks for the side |
| `--layer-codebooks` | none | HQ: also write OUTPUT.picol, a layer up to this many codebooks (2–16, not 10) |
| `--layer-side-codebooks` | `--layer-codebooks` | HQ mid/side or parametric base: the side's codebooks with the layer |
| `--split-codebooks N,...` | none | HQ: also write `OUTPUT_qN.pico` for each N (1 to one less than `--codebooks`), base-only files cut from the same encode, with the main file's stereo layout and tags |
| `--ps-bands` | `20` | HQ parametric stereo: parameter bands, 20 or 10 (about half the rate) |
| `--ps-frames` | `8` | HQ parametric stereo: frames per parameter set, 1, 2, 4, 8 (10.8 sets/s) or 16; the rate is about inversely proportional |
| `-b, --bandwidth` | `6` | EnCodec only: target kbps; sets the number of codebooks |
| `--preset` | none | EnCodec only: `music24`, `music12` or `music6` (implies `encodec-48k`); the flags below override it |
| `--stride` | 47520 | EnCodec 48 kHz only (as are `--crossfade`, `--beam` and `--table`): samples between segment starts, 24000–48000 |
| `--crossfade` | `triangle` | `triangle` (EnCodec's) or `edge` (skips the damaged segment edges; helps with short overlaps) |
| `--beam` | `8` | Quantiser beam width. `--beam 1` gives the reference implementation's greedy codes |
| `--loop` | off | Encode as a gapless loop |
| `--tag KEY=value` | none | A comment (TITLE, ARTIST, LICENSE, ...); repeatable. Replaces the input's tags with the same KEY |
| `--skip-tags` | off | Don't copy the input file's own tags (Vorbis comments, FLAC, ID3, MP4) into the output; by default they are copied |
| `--table` | the model's default | The cx2 table to code with |
| `--threads` | all cores | Worker threads |

Every decode ends in a look-ahead peak limiter, which lowers the gain smoothly around any sample the decoder
puts over full scale (WHITEPAPER §3.4). `decode` takes `--float` (32-bit float WAV), `--rescale` (scale the
whole file down to fit, with no limiter) and `--no-limit` (the decoder's raw output, for measurements). HQ files decode with the Vocos (iSTFT) decoder, `weights/dac44_vocos.safetensors`; at 1 to 5 codebooks its post-filter removes most frame-boundary clicks and a declicker repairs those left on the frame grid (WHITEPAPER §2.6–2.7). `roundtrip` encodes and decodes in one step. `info` prints the headers, the tags and the bitrate.

## The `.pico` format

A `.pico` file is an Ogg stream (RFC 3533) of the `cx2` scheme: an identification header, an optional comment
header, then one range-coded chunk per page. Each page decodes on its own, so a player can seek to any page;
granule positions, the pre-skip, the end trim and the loop flag give sample-exact trims and gapless loops, as in
Ogg Opus. The scales are quantised to 12 bits in the encoder. See [FORMAT.md](FORMAT.md).

The cx2 coder is lossless on the codes. HQ codes take about 7.9 bits each at 9 codebooks (7.1 at 3) instead
of 10. On EnCodec files it saves 14–30% against plainly packed 10-bit codes:

| Preset | Smaller by |
|---|---|
| `music24` | 14–20% |
| `music12` | 18–26% |
| `music6` | 21–30% |

The lower figure is on a harder, more varied test set (pop, vocals). It decodes far faster than the neural
decoders (tens of times real time on one thread).

Three tables ship in `models/`:

| Table | What it is |
|---|---|
| `cx2_dac44.ecxm` | HQ, every codebook count |
| `cx2_encodec_48khz_net2_v5.ecxm` | EnCodec 48 kHz, with the trained network expert (`net48v2`) |
| `cx2_encodec_24khz_v5.ecxm` | EnCodec 24 kHz |

A file names its table by hash and decodes only with that exact table, so a file made with any other table must
be re-encoded. The tables are self-contained (they hold
the codebook centroids), so a decoder needs only the table and the decoder half of the weights.

## In the browser

Both decoders take the same `.pico` files, stream audio as it decodes, honour loops and trims, and are written
in strict TypeScript. The cx2 decode is the same Rust code in both, compiled to WebAssembly, so the codes are
bit-exact with the command line.

- **WebAssembly** (`wasm/`): plays HQ and EnCodec files, works everywhere, can seek, and takes HQ files'
  `.picol` layers. The threaded build is used when the page is
  cross-origin isolated (COOP/COEP headers on HTTPS or `localhost`); otherwise a single-threaded build runs. Over
  plain HTTP on a LAN, only the single-threaded build is available. It still decodes 48 kHz stereo faster than
  real time, but serve over HTTPS (a local certificate is fine) to get WebGPU and threads. See
  [`wasm/README.md`](wasm/README.md) and [`wasm/INTEGRATION-gaim.md`](wasm/INTEGRATION-gaim.md).
- **WebGPU** (`web/`): plays HQ and EnCodec files, seeks and takes `.picol` layers. The networks run on the
  GPU in a worker, the rest in WebAssembly (HQ: cx2, spectrum, declicker, limiter, seeks; EnCodec: cx2, with
  the limiter and trimmer as TypeScript ports). It needs a secure context
  (HTTPS or `localhost`) and a hardware GPU. `PicotoneDecoder.create({ backend })` takes `'wasm'` (the default),
  `'webgpu'` or `'auto'` (the GPU if it starts, else WebAssembly, and WebAssembly after a device loss). See
  [`web/README.md`](web/README.md) and [`wasm/README.md`](wasm/README.md).

| Decoder | Stereo decode speed |
|---|---|
| WebAssembly, single thread, HQ | about 4.2–4.7× real time |
| WebAssembly, EnCodec 48 kHz, threaded (8 threads) | about 12× |
| WebAssembly, EnCodec 48 kHz, single thread | about 5× (6× in browsers with relaxed SIMD) |
| WebGPU, HQ stereo (through the worker, Radeon 780M iGPU) | 33–45× |
| WebGPU, EnCodec 48 kHz stereo (through the worker, Radeon 780M iGPU) | 32–41× |

Playback starts while the rest decodes: first audio arrives after about 0.1–0.3 s for EnCodec in WebAssembly,
and for HQ about 0.2–0.3 s at q6 and above or about 0.8 s at q1–q5. On WebGPU (Radeon 780M iGPU, headless Chrome on
Windows, f32 weights, speed varying about 20% between runs) the first chunk is 63–78 ms for HQ and 83–89 ms for
EnCodec; after a seek it is 82–100 ms for HQ at q9 (up to about 330 ms at q5) and 124–149 ms for EnCodec. WebGPU
output is 114.3–117.7 dB (HQ) and 118.8–126.4 dB (EnCodec f32) against the native decoder.

## In foobar2000

`foo_input_pico` (`foobar/`) is a foobar2000 input component for Windows, for the 32-bit and 64-bit players. It plays
HQ and EnCodec `.pico` files, seeks, shows the tags, and uses an HQ file's `.picol` layer when one lies next to
it (`song.pico` + `song.picol`). The decoding is the library's streaming player, linked into the component, so
the output is the same as the command line's. Build and install it with
`powershell -ExecutionPolicy Bypass -File foobar\build.ps1 -Install`, or install the
`foobar\build\foo_input_pico.fb2k-component` it packs from foobar2000's Components page. See
[`foobar/README.md`](foobar/README.md).

## In FFmpeg

`ffmpeg/` adds a `libpicotone` demuxer and muxer to FFmpeg 8.1: `ffmpeg -i song.pico song.flac` decodes (with the
`.picol` next to it, and exact seeks), and `ffmpeg -i song.flac -codebooks 3 song.pico` encodes, byte for byte as
`picotone encode` does. `bash ffmpeg/build.sh linux` or `windows` (on Linux or WSL) builds `ffmpeg` and `ffprobe`
with it; the programs are GPLv3. See [`ffmpeg/README.md`](ffmpeg/README.md).

## From C

`ffi/` (picotone-ffi) is a static library with a C interface, [`ffi/include/picotone.h`](ffi/include/picotone.h):
the streaming player (`pt_open`, `pt_decode`) and the encoder (`pt_encoder_new`, `pt_encoder_set` with the
`picotone encode` flag names, `pt_encoder_push`, `pt_encoder_finish`), whose output is byte for byte the command
line's. The foobar2000 component and the FFmpeg wrapper link it. `cargo test --release --manifest-path
ffi\Cargo.toml` checks the encoder against the command line (build the command line first).

## From Python

`python/` (picotone-py, built with [maturin](https://www.maturin.rs/)) is the `picotone` Python package: one abi3
wheel for Python 3.11 and later.

```python
import picotone

models = picotone.Models.load("path/to/weights", "path/to/models")   # or set the variables below
picotone.encode(models, pcm, 44100, "song.pico", loop=True, tags={"TITLE": "Song"})  # pcm: (frames, channels)
picotone.info("song.pico")           # {"codec", "rate", "channels", "samples", "duration", "loop", "tags", ...}
```

- **Where the weights come from.** `Models.load(weights_dir, tables_dir)` takes the folders. Without them it reads
  `$PICOTONE_WEIGHTS` and `$PICOTONE_TABLES`; without those, it falls back to the `weights/` and `models/` of the
  checkout the package was built from, but only when the files there are real (not Git LFS pointers). Otherwise
  it raises `picotone.PicotoneError` naming the missing file and these options. Point the variables at a picotone
  checkout of your own with the LFS files fetched (`git lfs pull` there), not at uv's cache.
- `Models.load` checks every weights and tables file. One `Models` per pair of folders is cached for the process;
  the networks load on the first encode that needs them.
- `encode` takes `picotone encode`'s `preset`, `fast`, `loop` and tags, and releases the GIL while it codes. `pcm`
  is frames x channels (1-D is mono); float samples are used as they are (full scale 1.0), int16 and int32 are
  scaled to full scale, and other dtypes are refused. More than 2 channels with fewer frames than channels is taken
  as transposed and refused (pass `pcm.T`). The file is written under a temporary name and renamed into place, so
  a failure leaves an existing file as it was. Bad values, encode failures and panics raise `PicotoneError`.
- `info` reads the headers, as `picotone info` does.

From another uv project: `picotone = { git = "https://github.com/rbroderi/picotone", subdirectory = "python" }`
under `[tool.uv.sources]` (installing builds the Rust, so it needs cargo). uv skips Git LFS files by default, so
the build's fallback folders hold only pointers: set `PICOTONE_WEIGHTS` and `PICOTONE_TABLES`, or add `lfs = true`
to that source (or set `UV_GIT_LFS=1`) so uv fetches the weights with the checkout. In `python/`: `uv sync`, then
`uv run pytest --timeout 120`; `uv run maturin build --release` makes the wheel in `python/target/wheels/`.

## As a library

```toml
picotone = { path = "../picotone", default-features = false }           # no audio file I/O
picotone = { path = "../picotone", features = ["audio-io"] }            # plus file reading and WAV writing
```

The main entry points:

- `encode::encode`: codes an in-memory `audio::Audio` to `.pico` bytes (and a `.picol` layer's), byte for byte as
  `picotone encode` does, with `encode::Options` (the command's flags and defaults); `encode::Models` loads the
  networks and tables on first use and keeps them. `encode::weights_dir` and `encode::tables_dir` find the folders
  as the command line does.
- `player::Player`: a streaming player for any `.pico` file (with its `.picol`), from any sample, a block at a
  time, limited (`limiter::Limiter`); the browser decoder and the foobar2000 component use it.
- `pico::DacStream::parse` (with `attach_layer` for a `.picol`) and `hqstream::HqStream`: HQ streams, decoded page by
  page.
- `Encodec::from_bytes` and `ModelKind::load_with(dir, LoadOptions)`: load only the EnCodec encoder, decoder or
  codebooks you need.
- `encode_with`, `decode_with`: whole files, as codes.
- `pico::write`, `pico::Stream::parse`, `Stream::decode_page`: the `.pico` container, a page at a time.
- `cx2::Model::from_table`: load a table.
- `decode_segment` with `overlap_add()`, and `stream_decoder()`: decode as you go, with memory bounded by the
  chunk size.

## Development

```powershell
cargo fmt --check
cargo clippy --all-targets
cargo test --release
```

The crate forbids `unsafe` and denies the clippy `pedantic`, `nursery` and `cargo` groups. Python tooling uses
[uv](https://docs.astral.sh/uv/) with `pyproject.toml` (`tools/`, `train/`). `tools/parity.py` checks the
greedy codes (`--beam 1`) and the decoder against the Hugging Face reference implementation; it is a test only.

## Licence

The code is licensed under the [GNU General Public License v3.0](LICENSE) or later. The foobar2000 component
and the C interface (`foobar/`, `ffi/`, and the DLL they build with picotone's library inside) are licensed under the
[GNU Lesser General Public License v3.0](foobar/COPYING.LESSER) or later. The FFmpeg files (`ffmpeg/libavformat/`)
are LGPL-2.1-or-later, like FFmpeg's.

picotone runs Meta's EnCodec model weights and weights derived from Descript's DAC, both MIT-licensed. Any copy
of the weights, including the browser model files, must carry their notices (Meta's in [`LICENSES/EnCodec-MIT.txt`](LICENSES/EnCodec-MIT.txt), which the browser
exporters copy next to every model file; `weights/DAC-MIT.txt` and the HQ weights' `.NOTICE.txt` files). This is an independent project, not
affiliated with Meta or Descript.
For every credit and dependency licence, see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
