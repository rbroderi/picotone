//! WebAssembly bindings for picotone's decoder.
//!
//! A [`Tables`] holds the cx2 entropy tables, found by the hash a `.pico`
//! stream stores. A [`Decoder`] holds one decoder network: a decoder-only
//! EnCodec model, or the HQ decoder of DAC 44 kHz codes (`dac44_vocos`).
//! [`Decoder::open`] parses a `.pico` file into a [`Stream`], and
//! [`Stream::decode_next`] decodes the next part of it, returning only samples
//! that later input can no longer change, so playback can start before the
//! whole file is decoded. The cx2 decode runs page by page in step with the
//! network, in the same integer Rust code as the native decoder, so the codes
//! are bit-identical on every machine.
//!
//! [`readCodes`](read_codes) and [`CodePages`] decode only the codes of an
//! EnCodec file (for the WebGPU decoder, which runs the network on the GPU).
//! [`HqSplitStream`] does the same for an HQ file: the library plans windows
//! of network input and turns the network's output into samples, while the
//! network itself runs outside.
//!
//! The decode is the library's [`Player`], shared with the native player
//! plugin: its output equals a whole-file decode bit for bit, and memory
//! depends on the chunk size, not on the file length.

use anyhow::{Context as _, Result, bail, ensure};
use picotone::dac;
use picotone::hqstream::HqDecoder as _;
use picotone::limiter;
use picotone::model::Encodec;
use picotone::nn::Seq;
use picotone::pico::{self, ChannelLayout, Codec, DacInfo, DacStream, Info};
use picotone::player::{self, ExternalHq, HQ_MODEL, Net, Pages, Player, SplitPlayer};
use picotone::vocos::{self, VocosDecoder};
use picotone::weights::Weights;
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = performance, js_name = now)]
    fn performance_now() -> f64;
}

/// Milliseconds from an arbitrary origin.
#[cfg(target_arch = "wasm32")]
fn now_ms() -> f64 {
    performance_now()
}

/// Milliseconds from an arbitrary origin.
#[cfg(not(target_arch = "wasm32"))]
fn now_ms() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    ORIGIN.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
}

/// Bytes of WebAssembly memory: its peak so far, since it never shrinks.
#[cfg(target_arch = "wasm32")]
fn memory_bytes() -> usize {
    core::arch::wasm32::memory_size::<0>() * 65_536
}

/// Bytes of WebAssembly memory (0 off wasm).
#[cfg(not(target_arch = "wasm32"))]
const fn memory_bytes() -> usize {
    0
}

/// The memory size at each phase of a load, in order.
#[derive(Debug, Default)]
struct Phases(Vec<(&'static str, usize)>);

impl Phases {
    fn mark(&mut self, phase: &'static str) {
        self.0.push((phase, memory_bytes()));
    }

    fn json(&self) -> String {
        let map: serde_json::Map<String, serde_json::Value> = self
            .0
            .iter()
            .map(|&(phase, bytes)| (phase.to_owned(), serde_json::json!(bytes)))
            .collect();
        serde_json::Value::Object(map).to_string()
    }
}

#[cfg(feature = "threads")]
pub use wasm_bindgen_rayon::init_thread_pool;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = error)]
    fn console_error(message: &str);
}

/// Sends panic messages to `console.error`; a panic still aborts (traps).
#[wasm_bindgen(start)]
pub fn start() {
    std::panic::set_hook(Box::new(|info| {
        console_error(&format!("picotone panicked: {info}"));
    }));
}

/// Whether this build was compiled with the Web Worker thread pool.
#[wasm_bindgen(js_name = isThreadedBuild)]
#[must_use]
#[expect(
    clippy::missing_const_for_fn,
    reason = "wasm_bindgen cannot export const fns"
)]
pub fn is_threaded_build() -> bool {
    cfg!(feature = "threads")
}

/// Number of threads rayon runs on: 1 in the single-threaded build.
#[wasm_bindgen(js_name = threadCount)]
#[must_use]
pub fn thread_count() -> usize {
    rayon::current_num_threads()
}

/// Parses a `.pico` file's headers and page index and returns them as JSON.
///
/// The fields: `{"model", "sampleRate", "channels", "audioLength",
/// "codedLength", "numCodebooks", "stride", "crossfade", "preSkip",
/// "endTrim", "loop", "tableHash", "pageLength", "lengthInHeader",
/// "outputGain", "tags"}`. `audioLength` is the playable length,
/// `codedLength` the coded one; `stride` is null for the causal model.
///
/// HQ files (`"model": "dac44"`) have `stride` and `crossfade` null,
/// `numCodebooks` the largest count, and also `"codebooks"` (per coded
/// channel), `"layout"` (`mono`, `lr`, `ms` or `parametric`) and
/// `"codebookHash"`.
///
/// # Errors
/// Fails on a malformed or damaged file.
#[wasm_bindgen(js_name = readHeader)]
pub fn read_header(pico_bytes: &[u8]) -> Result<String, JsError> {
    header_json(pico_bytes)
        .map(|v| v.to_string())
        .map_err(|e| to_js(&e))
}

fn header_json(bytes: &[u8]) -> Result<serde_json::Value> {
    Ok(match pico::codec_of(bytes)? {
        Codec::Encodec(_) => info_json(&pico::Stream::parse(bytes)?.info),
        Codec::Dac44 => dac_info_json(&DacStream::parse(bytes)?.info),
    })
}

fn info_json(info: &Info) -> serde_json::Value {
    let (rate, channels) = match info.model {
        picotone::ModelKind::Mono24k => (24_000, 1),
        picotone::ModelKind::Stereo48k => (48_000, 2),
    };
    serde_json::json!({
        "model": info.model.name(),
        "sampleRate": rate,
        "channels": channels,
        "audioLength": info.playable_samples(),
        "codedLength": info.audio_length,
        "numCodebooks": info.num_codebooks,
        "stride": info.stride,
        "crossfade": info.crossfade.code(),
        "preSkip": info.pre_skip,
        "endTrim": info.end_trim,
        "loop": info.looped,
        "tableHash": format!("{:016x}", info.table_hash),
        "pageLength": info.page_length,
        "lengthInHeader": info.length_in_header,
        "outputGain": info.output_gain,
        "tags": info.tags,
    })
}

fn dac_info_json(info: &DacInfo) -> serde_json::Value {
    let layout = match info.layout {
        ChannelLayout::Mono => "mono",
        ChannelLayout::LeftRight => "lr",
        ChannelLayout::MidSide => "ms",
        ChannelLayout::Parametric(_) => "parametric",
    };
    serde_json::json!({
        "model": HQ_MODEL,
        "sampleRate": dac::SAMPLE_RATE,
        "channels": info.layout.output_channels(),
        "layout": layout,
        "codebooks": info.codebooks,
        "codebookHash": format!("{:016x}", info.codebook_hash),
        "audioLength": info.playable_samples(),
        "codedLength": info.audio_length,
        "numCodebooks": info.codebooks.iter().copied().max().unwrap_or(0),
        "stride": null,
        "crossfade": null,
        "preSkip": info.pre_skip,
        "endTrim": info.end_trim,
        "loop": info.looped,
        "tableHash": format!("{:016x}", info.table_hash),
        "pageLength": info.page_length,
        "lengthInHeader": info.length_in_header,
        "outputGain": info.output_gain,
        "tags": info.tags,
    })
}

/// Refuses HQ files on the codes-only (WebGPU) paths.
fn ensure_encodec(bytes: &[u8]) -> Result<()> {
    if pico::codec_of(bytes)? == Codec::Dac44 {
        bail!("HQ files have no EnCodec codes: decode them through HqSplitStream or Decoder.open");
    }
    Ok(())
}

/// The cx2 entropy tables a page can decode with, keyed by their hash: EnCodec
/// tables (`ECXM` version 5) and HQ tables (`ECXH`).
///
/// Tables live as long as the module instance (streams borrow them across
/// calls), so `free()` releases only the handle.
#[wasm_bindgen]
#[derive(Debug, Default)]
pub struct Tables {
    inner: player::Tables,
}

#[wasm_bindgen]
impl Tables {
    /// An empty set.
    #[wasm_bindgen(constructor)]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a self-contained (version 5) `.ecxm` table or an HQ table and
    /// returns its hash as 16 hex digits. Adding a table twice keeps one copy.
    ///
    /// # Errors
    /// Fails when the bytes are not a valid table of either kind.
    pub fn add(&mut self, table: &[u8]) -> Result<String, JsError> {
        self.add_table(table).map_err(|e| to_js(&e))
    }

    /// Whether the table with this hash (16 hex digits) is loaded.
    #[must_use]
    pub fn has(&self, hash: &str) -> bool {
        u64::from_str_radix(hash, 16).is_ok_and(|h| self.inner.has(h))
    }
}

impl Tables {
    fn add_table(&mut self, table: &[u8]) -> Result<String> {
        Ok(format!("{:016x}", self.inner.add(table)?))
    }
}

/// A file's codes, decoded without the network (for the WebGPU decoder).
#[wasm_bindgen]
#[derive(Debug)]
pub struct Codes {
    info: String,
    values: Vec<u16>,
    scales: Vec<f32>,
}

#[wasm_bindgen]
impl Codes {
    /// The header as [`readHeader`](read_header) gives it, plus
    /// `"segmentFrames"`: latent frames per segment (one entry for the causal model).
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn info(&self) -> String {
        self.info.clone()
    }

    /// All codes, frame-major (`[frame][codebook]`), segments one after another.
    #[must_use]
    pub fn codes(&self) -> Vec<u16> {
        self.values.clone()
    }

    /// One scale per segment (empty for the causal model).
    #[must_use]
    pub fn scales(&self) -> Vec<f32> {
        self.scales.clone()
    }
}

/// Decodes every page of a `.pico` file into codes and scales.
///
/// # Errors
/// Fails when the file is malformed or damaged, or its table is not in `tables`.
#[wasm_bindgen(js_name = readCodes)]
pub fn read_codes(pico_bytes: &[u8], tables: &Tables) -> Result<Codes, JsError> {
    codes_of(pico_bytes, tables).map_err(|e| to_js(&e))
}

/// A file's codes, range-decoded one Ogg page at a time (for the WebGPU
/// decoder, so its first audio does not wait for the whole file).
#[wasm_bindgen]
#[derive(Debug)]
pub struct CodePages {
    info: String,
    plan: String,
    pages: Pages,
    /// Segments (frames, for the causal model) of the first page to drop: a
    /// seek into the page.
    skip: usize,
    /// The page the first read is of.
    first_page: usize,
}

#[wasm_bindgen]
impl CodePages {
    /// Parses a `.pico` file and finds its table; decodes nothing yet. The
    /// first page read is the one that holds the segment a decode starting at
    /// playable sample `start_sample` needs (see [`CodePages::plan`]); with 0
    /// it is the first page.
    ///
    /// # Errors
    /// Fails when the file is malformed, its table is not in `tables`, or
    /// `start_sample` is past the end.
    #[wasm_bindgen(constructor)]
    pub fn new(pico_bytes: &[u8], tables: &Tables, start_sample: usize) -> Result<Self, JsError> {
        Self::open(pico_bytes, tables, start_sample).map_err(|e| to_js(&e))
    }

    fn open(bytes: &[u8], tables: &Tables, start_sample: usize) -> Result<Self> {
        ensure_encodec(bytes)?;
        let stream = pico::Stream::parse(bytes)?;
        let table = tables.inner.for_stream(&stream.info)?;
        let playable = stream.info.playable_samples();
        ensure!(
            start_sample < playable,
            "start sample {start_sample} is past the end ({playable} samples)"
        );
        // The limiter reads LOOKBACK samples before the first one it returns.
        let pre_roll = start_sample.min(limiter::LOOKBACK);
        let seek = player::encodec_seek(&stream, start_sample - pre_roll)?;
        let mut info = info_json(&stream.info);
        info["segmentFrames"] = serde_json::json!(stream.segment_frames);
        let plan = serde_json::json!({
            "preRoll": pre_roll,
            "firstSegment": seek.first_segment,
            "rawStart": seek.raw_start,
            "trimPreSkip": seek.trim_pre_skip,
            "trimLength": seek.trim_length,
            "trimLoop": seek.trim_looped,
            "drop": seek.drop,
        });
        let mut pages = Pages::new(stream, table, now_ms);
        pages.start_at(seek.first_page);
        Ok(Self {
            info: info.to_string(),
            plan: plan.to_string(),
            pages,
            skip: seek.skip,
            first_page: seek.first_page,
        })
    }

    fn next_page(&mut self) -> Result<Option<Codes>> {
        let skip = std::mem::take(&mut self.skip);
        Ok(self.pages.next_page()?.map(|frames| {
            let frames = &frames[skip.min(frames.len())..];
            Codes {
                info: String::new(),
                scales: frames.iter().filter_map(|f| f.scale).collect(),
                values: frames
                    .iter()
                    .flat_map(|f| f.codes.iter().copied())
                    .collect(),
            }
        }))
    }

    /// As [`Codes::info`].
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn info(&self) -> String {
        self.info.clone()
    }

    /// How a decode from the start sample runs, as JSON: `{"preRoll",
    /// "firstSegment", "rawStart", "trimPreSkip", "trimLength", "trimLoop",
    /// "drop"}`. The codes start at segment `firstSegment` (coded sample
    /// `rawStart`). The decoded samples go through a trimmer made with
    /// `trimPreSkip`, `trimLength` and `trimLoop`, then the first `drop` are
    /// removed, then the limiter runs and its first `preRoll` samples are
    /// dropped: the first one left is the start sample.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn plan(&self) -> String {
        self.plan.clone()
    }

    /// Ogg pages [`nextPage`](Self::decode_next) yields: from the page the
    /// start sample needs to the last (all of them for a start at 0).
    #[wasm_bindgen(getter, js_name = pageCount)]
    #[must_use]
    #[expect(
        clippy::missing_const_for_fn,
        reason = "wasm_bindgen cannot export const fns"
    )]
    pub fn page_count(&self) -> usize {
        self.pages.stream().pages.len() - self.first_page
    }

    /// The next page's codes (its segments, or for the causal model its
    /// latent frames), or `undefined` after the last page.
    ///
    /// # Errors
    /// Fails when the page is damaged or missing.
    #[wasm_bindgen(js_name = nextPage)]
    pub fn decode_next(&mut self) -> Result<Option<Codes>, JsError> {
        self.next_page().map_err(|e| to_js(&e))
    }
}

fn codes_of(bytes: &[u8], tables: &Tables) -> Result<Codes> {
    ensure_encodec(bytes)?;
    let stream = pico::Stream::parse(bytes)?;
    let table = tables.inner.for_stream(&stream.info)?;
    let frames = stream.decode_all(table)?;
    let mut info = info_json(&stream.info);
    info["segmentFrames"] = serde_json::json!(stream.segment_frames);
    Ok(Codes {
        info: info.to_string(),
        scales: frames.iter().filter_map(|f| f.scale).collect(),
        values: frames.into_iter().flat_map(|f| f.codes).collect(),
    })
}

/// A decoder network: a decoder-only EnCodec model (`encodec_24khz`,
/// `encodec_48khz`) or the HQ decoder (`dac44_vocos`).
///
/// The network lives as long as the module instance: streams borrow it
/// across calls, so `free()` releases only the handle, not the weights. Load
/// each network once per worker (the worker does) and terminate the worker
/// to release everything.
#[wasm_bindgen]
#[derive(Debug)]
pub struct Decoder {
    net: Net,
    /// WebAssembly memory after each phase of the build, as JSON.
    load_memory: String,
}

#[wasm_bindgen]
#[expect(
    clippy::missing_const_for_fn,
    reason = "wasm_bindgen cannot export const fns"
)]
impl Decoder {
    /// Builds network `name` from its `.json` config text and `.safetensors`
    /// bytes. For EnCodec those need to hold only the decoder and quantizer
    /// tensors; `dac44_vocos` takes its weight file as it is.
    ///
    /// The bytes stay in JavaScript: each tensor is read from them when it is
    /// packed, a piece at a time, so WebAssembly memory never holds the file.
    /// The caller can drop its buffer once this returns.
    ///
    /// # Errors
    /// Fails when the inputs do not describe a valid decoder.
    #[wasm_bindgen(constructor)]
    pub fn new(
        name: &str,
        config_json: &str,
        safetensors: &js_sys::Uint8Array,
    ) -> Result<Self, JsError> {
        let len = safetensors.length();
        let read = move |offset: u64, buf: &mut [u8]| -> Result<()> {
            let start = u32::try_from(offset)?;
            let end = u32::try_from(buf.len())
                .ok()
                .and_then(|n| start.checked_add(n))
                .filter(|&end| end <= len)
                .context("read past the end of the weights")?;
            safetensors.subarray(start, end).copy_to(buf);
            Ok(())
        };
        Weights::from_reader(u64::from(len), Box::new(read))
            .and_then(|weights| Self::build(name, config_json, &weights))
            .map_err(|e| to_js(&e))
    }

    /// WebAssembly memory in bytes after each phase of building the network,
    /// as a JSON object from phase name to bytes, in order. The memory never
    /// shrinks, so each value is the peak up to that phase.
    #[wasm_bindgen(getter, js_name = loadMemory)]
    #[must_use]
    pub fn load_memory(&self) -> String {
        self.load_memory.clone()
    }

    /// Network name, e.g. `encodec_48khz` or `dac44_vocos`.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn name(&self) -> String {
        match self.net {
            Net::Encodec(model) => model.name().to_owned(),
            Net::Hq(decoder) => decoder.name().to_owned(),
        }
    }

    /// The code space of the files it decodes, as `readHeader` names it
    /// (`model`): `encodec_24khz`, `encodec_48khz` or `dac44`.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn model(&self) -> String {
        match self.net {
            Net::Encodec(model) => model.name().to_owned(),
            Net::Hq(_) => HQ_MODEL.to_owned(),
        }
    }

    /// Output sample rate in Hz.
    #[wasm_bindgen(getter, js_name = sampleRate)]
    #[must_use]
    pub fn sample_rate(&self) -> usize {
        match self.net {
            Net::Encodec(model) => model.config().sampling_rate,
            Net::Hq(_) => 44_100,
        }
    }

    /// Most output channels (an HQ file has 1 or 2, as its header says).
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn channels(&self) -> usize {
        match self.net {
            Net::Encodec(model) => model.config().audio_channels,
            Net::Hq(_) => 2,
        }
    }

    /// Parses a `.pico` file for this network, to be decoded from its start.
    ///
    /// # Errors
    /// Fails when the file is malformed, truncated, made for another model, or
    /// coded with a table `tables` lacks.
    pub fn open(&self, pico_bytes: &[u8], tables: &Tables) -> Result<Stream, JsError> {
        Stream::new(self.net, pico_bytes, None, tables, 0).map_err(|e| to_js(&e))
    }

    /// Like [`open`](Self::open), but the first returned sample is playable
    /// sample `start_sample`. The 48 kHz model starts at the segment that
    /// sample needs (found from the page granules) and HQ files a few frames
    /// before it; the causal 24 kHz model and loops (whose end blends into
    /// their start) decode from the start and drop what comes before. The
    /// output equals the matching part of a whole-file decode, bit for bit.
    ///
    /// # Errors
    /// As [`open`](Self::open); also when `start_sample` is past the end.
    #[wasm_bindgen(js_name = openAt)]
    pub fn open_at(
        &self,
        pico_bytes: &[u8],
        tables: &Tables,
        start_sample: usize,
    ) -> Result<Stream, JsError> {
        Stream::new(self.net, pico_bytes, None, tables, start_sample).map_err(|e| to_js(&e))
    }

    /// Like [`open_at`](Self::open_at), for an HQ file with its enhancement
    /// layer (`.picol`): decodes as the combined stream. The output equals the
    /// one-file encode of the combined codebooks.
    ///
    /// # Errors
    /// As [`open_at`](Self::open_at); also when the layer is not this file's,
    /// or any of its pages is damaged or missing. The caller then opens the
    /// file alone.
    #[wasm_bindgen(js_name = openLayered)]
    pub fn open_layered(
        &self,
        pico_bytes: &[u8],
        layer_bytes: &[u8],
        tables: &Tables,
        start_sample: usize,
    ) -> Result<Stream, JsError> {
        Stream::new(
            self.net,
            pico_bytes,
            Some(layer_bytes),
            tables,
            start_sample,
        )
        .map_err(|e| to_js(&e))
    }
}

impl Decoder {
    /// Builds the network from its tensors; `parsed` is the memory once the
    /// header is read, `packed` once every tensor is packed.
    fn build(name: &str, config_json: &str, w: &Weights<'_>) -> Result<Self> {
        let mut phases = Phases::default();
        phases.mark("parsed");
        let net = if name == vocos::NAME {
            let decoder = VocosDecoder::from_weights(w).context("building the HQ decoder")?;
            let decoder: &'static VocosDecoder = Box::leak(Box::new(decoder));
            Net::Hq(decoder)
        } else {
            Net::Encodec(Box::leak(Box::new(Encodec::decoder_from_weights(
                name,
                config_json,
                w,
            )?)))
        };
        phases.mark("packed");
        Ok(Self {
            net,
            load_memory: phases.json(),
        })
    }
}

/// A `.pico` file being decoded a few units at a time.
///
/// A unit is one coded segment (about 1 s) for segmented models, one second
/// of latent frames for causal models, and one page of frames (80 by
/// default, 0.93 s) for HQ files.
#[wasm_bindgen]
#[derive(Debug)]
pub struct Stream {
    player: Player,
}

impl Stream {
    fn new(
        net: Net,
        bytes: &[u8],
        layer: Option<&[u8]>,
        tables: &Tables,
        start_sample: usize,
    ) -> Result<Self> {
        let player = Player::open(net, bytes, layer, &tables.inner, start_sample, now_ms)?;
        Ok(Self { player })
    }

    /// Decodes up to `max_units` more units, as a planar chunk.
    fn decode_units(&mut self, max_units: usize) -> Result<Option<Chunk>> {
        Ok(self
            .player
            .decode_units(max_units)?
            .map(|chunk| planar_chunk(chunk.offset, &chunk.audio)))
    }
}

/// Final samples `[sample][channel]` from playable sample `offset`, as a
/// planar chunk.
fn planar_chunk(offset: usize, audio: &Seq) -> Chunk {
    let length = audio.len();
    let channels = audio.channels();
    let mut planar = vec![0.0_f32; length * channels];
    for (t, row) in audio.data().chunks_exact(channels.max(1)).enumerate() {
        for (c, &v) in row.iter().enumerate() {
            planar[c * length + t] = v;
        }
    }
    Chunk {
        offset,
        length,
        channels,
        planar,
    }
}

#[wasm_bindgen]
#[expect(
    clippy::missing_const_for_fn,
    reason = "wasm_bindgen cannot export const fns"
)]
impl Stream {
    /// Model the file was encoded with.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn model(&self) -> String {
        self.player.model().to_owned()
    }

    /// Output sample rate in Hz.
    #[wasm_bindgen(getter, js_name = sampleRate)]
    #[must_use]
    pub fn sample_rate(&self) -> usize {
        self.player.sample_rate()
    }

    /// Output channel count.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn channels(&self) -> usize {
        self.player.channels()
    }

    /// Audio length in samples per channel, after the pre-skip and end trim.
    #[wasm_bindgen(getter, js_name = audioLength)]
    #[must_use]
    pub fn audio_length(&self) -> usize {
        self.player.audio_length()
    }

    /// Whether the file is a seamless loop.
    #[wasm_bindgen(getter, js_name = isLoop)]
    #[must_use]
    pub fn is_loop(&self) -> bool {
        self.player.is_loop()
    }

    /// Codebooks per latent frame (bandwidth); for HQ files the largest
    /// count of any coded channel.
    #[wasm_bindgen(getter, js_name = numCodebooks)]
    #[must_use]
    pub fn num_codebooks(&self) -> usize {
        self.player.num_codebooks()
    }

    /// Milliseconds the cx2 (entropy) decode has taken so far.
    #[wasm_bindgen(getter, js_name = cx2Ms)]
    #[must_use]
    pub fn cx2_ms(&self) -> f64 {
        self.player.cx2_ms()
    }

    /// Milliseconds everything else (the network, stereo, trim) has taken.
    #[wasm_bindgen(getter, js_name = networkMs)]
    #[must_use]
    pub fn network_ms(&self) -> f64 {
        self.player.network_ms()
    }

    /// Number of units this stream decodes: coded segments, seconds of
    /// latent frames for causal models, or pages of frames for HQ files.
    #[wasm_bindgen(getter, js_name = segmentCount)]
    #[must_use]
    pub fn segment_count(&self) -> usize {
        self.player.unit_count()
    }

    /// Units decoded so far.
    #[wasm_bindgen(getter, js_name = segmentsDone)]
    #[must_use]
    pub fn segments_done(&self) -> usize {
        self.player.units_done()
    }

    /// Decodes up to `max_segments` more units and returns the samples that
    /// became final, or `undefined` once the whole file has been returned.
    ///
    /// # Errors
    /// Fails when `decoder` is not the model the stream was opened with or
    /// the codes do not fit it.
    #[wasm_bindgen(js_name = decodeNext)]
    pub fn decode_next(
        &mut self,
        decoder: &Decoder,
        max_segments: usize,
    ) -> Result<Option<Chunk>, JsError> {
        if decoder.model() != self.player.model() {
            return Err(JsError::new("stream was opened with another model"));
        }
        self.decode_units(max_segments).map_err(|e| to_js(&e))
    }
}

/// Final decoded samples `[offset, offset + length)`, planar.
#[wasm_bindgen]
#[derive(Debug)]
pub struct Chunk {
    offset: usize,
    length: usize,
    channels: usize,
    planar: Vec<f32>,
}

#[wasm_bindgen]
#[expect(
    clippy::missing_const_for_fn,
    reason = "wasm_bindgen cannot export const fns"
)]
impl Chunk {
    /// First sample, per channel, from the start of the playable audio.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Samples per channel.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn length(&self) -> usize {
        self.length
    }

    /// Channel count.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// A copy of channel `index` (a fresh, transferable `Float32Array`).
    ///
    /// # Errors
    /// Fails when `index` is not a channel.
    pub fn channel(&self, index: usize) -> Result<Vec<f32>, JsError> {
        let start = index
            .checked_mul(self.length)
            .filter(|_| index < self.channels)
            .ok_or_else(|| JsError::new("channel index out of range"))?;
        self.planar
            .get(start..start + self.length)
            .map(<[f32]>::to_vec)
            .ok_or_else(|| JsError::new("channel index out of range"))
    }
}

/// Values per frame of the HQ head's raw output: log-magnitudes, then phases,
/// of the 1025 bins.
const HEAD_WIDTH: usize = 2 * BINS;
/// Frequency bins of the HQ synthesis (a 2048-point transform).
const BINS: usize = 2 * dac::HOP + 1;

/// The HQ network as the library sees it when it runs outside.
///
/// It holds the codebooks that fold codes into network input and the frames
/// of context the network needs. It lives as long as the module instance,
/// like [`Decoder`]; `free()` releases only the handle.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy)]
pub struct HqNet {
    inner: &'static ExternalHq,
    post_filter: bool,
}

impl HqNet {
    fn create(codebooks: &[f32], context_frames: usize, post_filter: bool) -> Result<Self> {
        let net = ExternalHq::new(codebooks.to_vec(), context_frames)?;
        Ok(Self {
            inner: Box::leak(Box::new(net)),
            post_filter,
        })
    }
}

#[wasm_bindgen]
impl HqNet {
    /// A network with `codebooks` (`[16][1024][8]`, the weight file's
    /// `codebooks` tensor) and `context_frames` frames of context per side.
    /// `post_filter`: whether it has a post-filter.
    ///
    /// # Errors
    /// Fails when `codebooks` is not 16 x 1024 x 8 values.
    #[wasm_bindgen(constructor)]
    pub fn new(
        codebooks: &[f32],
        context_frames: usize,
        post_filter: bool,
    ) -> Result<Self, JsError> {
        Self::create(codebooks, context_frames, post_filter).map_err(|e| to_js(&e))
    }

    /// The hash of the codebooks as 16 hex digits, as a file's
    /// `codebookHash`.
    #[wasm_bindgen(getter, js_name = codebookHash)]
    #[must_use]
    pub fn codebook_hash(&self) -> String {
        format!("{:016x}", self.inner.codebook_hash())
    }
}

/// The frames the network decodes next, as if they were a whole file.
#[wasm_bindgen]
#[derive(Debug)]
pub struct HqWindow {
    start: usize,
    frames: usize,
    cut: (usize, usize),
    codebooks: Vec<u32>,
    post_filter: Vec<u8>,
    input: Vec<f32>,
}

#[wasm_bindgen]
#[expect(
    clippy::missing_const_for_fn,
    reason = "wasm_bindgen cannot export const fns"
)]
impl HqWindow {
    /// First rendered sample `pushSignals` takes for this window.
    #[wasm_bindgen(getter, js_name = cutFrom)]
    #[must_use]
    pub fn cut_from(&self) -> usize {
        self.cut.0
    }

    /// End of the rendered samples `pushSignals` takes for this window.
    #[wasm_bindgen(getter, js_name = cutTo)]
    #[must_use]
    pub fn cut_to(&self) -> usize {
        self.cut.1
    }

    /// The window's first frame, counted from the file's first frame (the
    /// codes it uses are those of frames `start..start + frames`).
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn start(&self) -> usize {
        self.start
    }

    /// Frames in the window.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Coded channels (1 for mono and parametric stereo, else 2).
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn channels(&self) -> usize {
        self.codebooks.len()
    }

    /// Codebooks per frame, per coded channel.
    #[must_use]
    pub fn codebooks(&self) -> Vec<u32> {
        self.codebooks.clone()
    }

    /// Per coded channel, 1 when the post-filter runs on it, else 0.
    #[wasm_bindgen(js_name = postFilter)]
    #[must_use]
    pub fn post_filter(&self) -> Vec<u8> {
        self.post_filter.clone()
    }

    /// The network's folded input, `[channel][frame][144]`.
    #[must_use]
    pub fn input(&self) -> Vec<f32> {
        self.input.clone()
    }
}

/// An HQ `.pico` file decoded with its network outside the library.
///
/// The library plans windows of input, the caller runs the network on them,
/// and [`HqSplitStream::push`] turns its output into samples. The samples
/// equal those of [`Stream`] bit for bit when the network's output equals the
/// library's own.
#[wasm_bindgen]
#[derive(Debug)]
pub struct HqSplitStream {
    player: SplitPlayer,
}

impl HqSplitStream {
    fn open(
        net: &HqNet,
        bytes: &[u8],
        layer: Option<&[u8]>,
        tables: &Tables,
        start_sample: usize,
        raw: bool,
    ) -> Result<Self> {
        let player = SplitPlayer::open(
            net.inner,
            net.post_filter,
            bytes,
            layer,
            &tables.inner,
            start_sample,
            raw,
            now_ms,
        )?;
        Ok(Self { player })
    }

    fn next_window(&mut self, max_frames: usize) -> Result<Option<HqWindow>> {
        let Some(window) = self.player.plan(max_frames)? else {
            return Ok(None);
        };
        let mut input = Vec::with_capacity(window.channels.iter().map(|c| c.input.len()).sum());
        let mut codebooks = Vec::new();
        let mut post_filter = Vec::new();
        for channel in &window.channels {
            codebooks.push(u32::try_from(channel.num_codebooks)?);
            post_filter.push(u8::from(channel.post_filter));
            input.extend_from_slice(&channel.input);
        }
        let cut = self.player.last_cut().unwrap_or((0, 0));
        Ok(Some(HqWindow {
            start: window.start,
            frames: window.frames,
            cut,
            codebooks,
            post_filter,
            input,
        }))
    }

    fn push_output(&mut self, head: &[f32], gains: &[f32]) -> Result<Option<Chunk>> {
        // The shape comes from the player's own queue, so the two cannot
        // fall out of step after an error.
        let (frames, flags) = self
            .player
            .waiting_window()
            .context("no window is waiting for the network's output")?;
        let (per_head, per_gain) = (frames * HEAD_WIDTH, frames * BINS);
        let filtered = flags.iter().filter(|&&f| f).count();
        ensure!(
            frames > 0 && head.len() == flags.len() * per_head,
            "{} head values; the window has {} channels of {frames} frames of {HEAD_WIDTH}",
            head.len(),
            flags.len()
        );
        ensure!(
            gains.len() == filtered * per_gain,
            "{} gain values; the window has {filtered} post-filter channels of {frames} frames of {BINS}",
            gains.len()
        );
        let heads: Vec<&[f32]> = head.chunks_exact(per_head).collect();
        let mut rest = gains;
        let gains: Vec<Option<&[f32]>> = flags
            .iter()
            .map(|&filtered| {
                filtered.then(|| {
                    let (own, tail) = rest.split_at(per_gain);
                    rest = tail;
                    own
                })
            })
            .collect();
        let chunk = self.player.supply(&heads, &gains)?;
        Ok(chunk.map(|chunk| planar_chunk(chunk.offset, &chunk.audio)))
    }
}

#[wasm_bindgen]
#[expect(
    clippy::missing_const_for_fn,
    reason = "wasm_bindgen cannot export const fns"
)]
impl HqSplitStream {
    /// Parses an HQ `.pico` file (and its enhancement layer `layer`, if any)
    /// for `net`; the first returned sample is playable sample
    /// `start_sample`. `raw` runs neither the declicker nor the limiter and
    /// starts exactly at `start_sample` (for measurements).
    ///
    /// # Errors
    /// Fails when the file is malformed, not an HQ file, coded with other
    /// codebooks or another table than `net` and `tables` hold, or
    /// `start_sample` is past the end; also when the layer is not the file's.
    /// The caller then opens the file alone.
    #[wasm_bindgen(constructor)]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "wasm_bindgen passes an optional buffer by value"
    )]
    pub fn new(
        net: &HqNet,
        pico_bytes: &[u8],
        layer: Option<Box<[u8]>>,
        tables: &Tables,
        start_sample: usize,
        raw: bool,
    ) -> Result<Self, JsError> {
        Self::open(net, pico_bytes, layer.as_deref(), tables, start_sample, raw)
            .map_err(|e| to_js(&e))
    }

    /// Output sample rate in Hz (44 100).
    #[wasm_bindgen(getter, js_name = sampleRate)]
    #[must_use]
    pub fn sample_rate(&self) -> usize {
        self.player.sample_rate()
    }

    /// Output channel count.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn channels(&self) -> usize {
        self.player.channels()
    }

    /// Audio length in samples per channel, after the pre-skip and end trim.
    #[wasm_bindgen(getter, js_name = audioLength)]
    #[must_use]
    pub fn audio_length(&self) -> usize {
        self.player.audio_length()
    }

    /// Whether the file is a seamless loop.
    #[wasm_bindgen(getter, js_name = isLoop)]
    #[must_use]
    pub fn is_loop(&self) -> bool {
        self.player.is_loop()
    }

    /// The largest codebook count of any coded channel (the layer counted).
    #[wasm_bindgen(getter, js_name = numCodebooks)]
    #[must_use]
    pub fn num_codebooks(&self) -> usize {
        self.player.num_codebooks()
    }

    /// Whether an enhancement layer is attached.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn layered(&self) -> bool {
        self.player.is_layered()
    }

    /// Coded channels (one for mono and parametric stereo).
    #[wasm_bindgen(getter, js_name = codedChannels)]
    #[must_use]
    pub fn coded_channels(&self) -> usize {
        self.player.coded_channels()
    }

    /// Frames the first window should cover so that the first chunk is not
    /// empty. Correctness does not depend on it.
    #[wasm_bindgen(getter, js_name = firstFrames)]
    #[must_use]
    pub fn first_frames(&self) -> usize {
        self.player.first_frames()
    }

    /// Frames per page.
    #[wasm_bindgen(getter, js_name = unitFrames)]
    #[must_use]
    pub fn unit_frames(&self) -> usize {
        self.player.unit_frames()
    }

    /// Frames this stream decodes.
    #[wasm_bindgen(getter, js_name = frameCount)]
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.player.frames_total()
    }

    /// Frames whose network output has been pushed.
    #[wasm_bindgen(getter, js_name = framesDone)]
    #[must_use]
    pub fn frames_done(&self) -> usize {
        self.player.frames_done()
    }

    /// Milliseconds the cx2 (entropy) decode has taken so far.
    #[wasm_bindgen(getter, js_name = cx2Ms)]
    #[must_use]
    pub fn cx2_ms(&self) -> f64 {
        self.player.cx2_ms()
    }

    /// Milliseconds everything else in the library has taken so far (the
    /// folded input, synthesis, stereo, trim, declicker, limiter).
    #[wasm_bindgen(getter, js_name = postMs)]
    #[must_use]
    pub fn post_ms(&self) -> f64 {
        self.player.post_ms()
    }

    /// The next window of at most `max_frames` frames beyond its context, or
    /// `undefined` once every frame is planned. Up to two may be out at once;
    /// their output is pushed in the order they were handed out.
    ///
    /// # Errors
    /// Fails when a page is damaged or missing.
    pub fn next(&mut self, max_frames: usize) -> Result<Option<HqWindow>, JsError> {
        self.next_window(max_frames).map_err(|e| to_js(&e))
    }

    /// The pages `next(maxFrames)` would range-decode, `[first, end)`; pages
    /// given with `supplyPage` are not decoded again.
    #[wasm_bindgen(js_name = pagesFor)]
    #[must_use]
    pub fn pages_for(&self, max_frames: usize) -> Vec<u32> {
        let r = self.player.pages_for(max_frames);
        vec![
            u32::try_from(r.start).unwrap_or(u32::MAX),
            u32::try_from(r.end).unwrap_or(u32::MAX),
        ]
    }

    /// Pages in the file.
    #[wasm_bindgen(getter, js_name = pageCount)]
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.player.page_count()
    }

    /// Takes page `index`'s codes as [`HqPages::decode`] returns them.
    ///
    /// # Errors
    /// Fails when the page was already used or the length does not fit.
    #[wasm_bindgen(js_name = supplyPage)]
    pub fn supply_page(&mut self, index: usize, codes: &[u16]) -> Result<(), JsError> {
        self.player.supply_page(index, codes).map_err(|e| to_js(&e))
    }

    /// As `push`, with the synthesis done elsewhere (`HqRender`): each coded
    /// channel's samples `cutFrom..cutTo` of the oldest window, one after
    /// another.
    ///
    /// # Errors
    /// Fails when no window is waiting or the length does not fit.
    #[wasm_bindgen(js_name = pushSignals)]
    pub fn push_signals(&mut self, signals: &[f32]) -> Result<Option<Chunk>, JsError> {
        let mut run = || -> Result<Option<Chunk>> {
            let (_, flags) = self
                .player
                .waiting_window()
                .context("no window is waiting for the network's output")?;
            let n = flags.len().max(1);
            ensure!(
                signals.len().is_multiple_of(n),
                "{} samples for {n} channels",
                signals.len()
            );
            let per = signals.len() / n;
            let split = signals
                .chunks_exact(per.max(1))
                .map(<[f32]>::to_vec)
                .collect();
            let chunk = self.player.supply_signals(split)?;
            Ok(chunk.map(|chunk| planar_chunk(chunk.offset, &chunk.audio)))
        };
        run().map_err(|e| to_js(&e))
    }

    /// Takes the network's output for the oldest window: `head` is
    /// `[channel][frame][2050]` (the head's raw output) and `gains` is
    /// `[frame][1025]` (the post-filter's raw output) for each channel whose
    /// window has the post-filter, in channel order. Returns the samples that
    /// became final, if any.
    ///
    /// # Errors
    /// Fails when no window is waiting or a length does not fit. A rejected
    /// push leaves the window waiting.
    pub fn push(&mut self, head: &[f32], gains: &[f32]) -> Result<Option<Chunk>, JsError> {
        self.push_output(head, gains).map_err(|e| to_js(&e))
    }

    /// After `next` returned `undefined` and every window was pushed: the
    /// samples still held back, then `undefined`.
    ///
    /// # Errors
    /// Fails when windows are still waiting or frames are left to plan.
    pub fn finish(&mut self) -> Result<Option<Chunk>, JsError> {
        self.player
            .finish()
            .map(|chunk| chunk.map(|chunk| planar_chunk(chunk.offset, &chunk.audio)))
            .map_err(|e| to_js(&e))
    }
}

/// An HQ file's pages, range-decoded one at a time in any order (for a
/// worker that decodes pages for an [`HqSplitStream`] elsewhere).
#[wasm_bindgen]
#[derive(Debug)]
pub struct HqPages {
    stream: DacStream,
    table: &'static picotone::cx2::hq::HqModel,
}

#[wasm_bindgen]
impl HqPages {
    /// Parses `pico_bytes` (with its layer, if any) for the tables.
    ///
    /// # Errors
    /// Fails when the file is malformed, the layer is not the file's or the
    /// table is not loaded.
    #[wasm_bindgen(constructor)]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "wasm_bindgen passes an optional buffer by value"
    )]
    pub fn new(
        pico_bytes: &[u8],
        layer: Option<Box<[u8]>>,
        tables: &Tables,
    ) -> Result<Self, JsError> {
        let open = || -> Result<Self> {
            let mut stream = DacStream::parse(pico_bytes)?;
            if let Some(layer) = layer.as_deref() {
                stream.attach_layer(layer)?;
            }
            let table = tables.inner.for_hq_stream(&stream.info)?;
            Ok(Self { stream, table })
        };
        open().map_err(|e| to_js(&e))
    }

    /// Pages in the file.
    #[wasm_bindgen(getter, js_name = pageCount)]
    #[must_use]
    #[expect(
        clippy::missing_const_for_fn,
        reason = "wasm_bindgen cannot export const fns"
    )]
    pub fn page_count(&self) -> usize {
        self.stream.spans.len()
    }

    /// Page `index`'s codes: each coded channel's `[frame][codebook]`, one
    /// after another.
    ///
    /// # Errors
    /// Fails when the page is damaged, missing or out of range.
    pub fn decode(&self, index: usize) -> Result<Vec<u16>, JsError> {
        self.stream
            .decode_page(self.table, index)
            .map(|page| page.concat())
            .map_err(|e| to_js(&e))
    }
}

/// The HQ synthesis (spectrum, inverse FFT, window, overlap-add) on its
/// own, for a worker that renders a window's coded channels.
#[wasm_bindgen]
#[derive(Debug)]
pub struct HqRender {
    synthesis: vocos::Synthesis,
    scratch: vocos::RenderScratch,
}

#[wasm_bindgen]
impl HqRender {
    /// A synthesis of the HQ decoder's size.
    ///
    /// # Errors
    /// Fails when the FFT cannot be planned.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Result<Self, JsError> {
        Ok(Self {
            synthesis: vocos::Synthesis::new(4 * dac::HOP).map_err(|e| to_js(&e))?,
            scratch: vocos::RenderScratch::new(),
        })
    }

    /// One coded channel's samples `from..to` of a window: `head` is the
    /// head's raw output `[frame][2050]`, `gains` the post-filter's raw
    /// gains `[frame][1025]` when the channel has it.
    ///
    /// # Errors
    /// Fails when the lengths do not fit.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "wasm_bindgen passes an optional buffer by value"
    )]
    pub fn render(
        &mut self,
        head: &[f32],
        gains: Option<Box<[f32]>>,
        from: usize,
        to: usize,
    ) -> Result<Vec<f32>, JsError> {
        let mut run = || -> Result<Vec<f32>> {
            let samples =
                self.synthesis
                    .render_head_with(head, gains.as_deref(), &mut self.scratch)?;
            ensure!(
                from <= to && to <= samples.len(),
                "cut {from}..{to} of {} samples",
                samples.len()
            );
            Ok(samples[from..to].to_vec())
        };
        run().map_err(|e| to_js(&e))
    }
}

fn to_js(error: &anyhow::Error) -> JsError {
    JsError::new(&format!("{error:#}"))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use picotone::ModelKind;
    use picotone::layout::{self, Crossfade};
    use picotone::model::EncodeParams;
    use picotone::pico::Layout;

    use picotone::cx2;
    use picotone::cx2::hq::HqModel;
    use picotone::hqstream::HqStream;
    use picotone::layout::Trimmer;
    use picotone::model::EncodedFrame;

    use super::*;

    /// The shipped default table of `kind`, from the repository's `models/`.
    fn table(kind: ModelKind) -> Result<Vec<u8>> {
        let name = match kind {
            ModelKind::Mono24k => "cx2_encodec_24khz_v5.ecxm",
            ModelKind::Stereo48k => "cx2_encodec_48khz_net2_v5.ecxm",
        };
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../models")
            .join(name);
        std::fs::read(&path).with_context(|| format!("reading {}", path.display()))
    }

    struct Case {
        kind: ModelKind,
        seconds: f64,
        stride: Option<usize>,
        crossfade: Crossfade,
        looped: bool,
        page_length: usize,
    }

    const STOCK48: Case = Case {
        kind: ModelKind::Stereo48k,
        seconds: 3.5,
        stride: Some(47_520),
        crossfade: Crossfade::Triangle,
        looped: false,
        page_length: 1,
    };

    /// Encodes a few seconds of synthetic audio into `.pico` and checks that
    /// streaming it in chunks of every size, from the start and from several
    /// seek points, reproduces the whole-file decode bit for bit.
    fn streams_like_whole_decode(case: &Case) -> Result<()> {
        let weights = Path::new(env!("CARGO_MANIFEST_DIR")).join("../weights");
        let model: &'static Encodec = Box::leak(Box::new(case.kind.load(&weights)?));
        let table_bytes = table(case.kind)?;
        let mut tables = Tables::new();
        let _hash = tables
            .add(&table_bytes)
            .map_err(|_| anyhow::anyhow!("bad table"))?;
        let cx = cx2::Model::from_table(&table_bytes)?;
        let cfg = model.config();
        let rate = cfg.sampling_rate;
        let channels = cfg.audio_channels;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "test signal synthesis"
        )]
        let (len, data) = {
            let len = (case.seconds * rate as f64) as usize;
            let data = (0..len * channels)
                .map(|i| {
                    let t = (i / channels) as f32 / rate as f32;
                    let c = (i % channels) as f32;
                    let tone = (t * 110.0f32.mul_add(c, 220.0) * std::f32::consts::TAU).sin();
                    0.3f32.mul_add(tone, 0.1 * (t * 3.0 * std::f32::consts::TAU).sin())
                })
                .collect();
            (len, data)
        };
        let mut audio = Seq::from_vec(len, channels, data)?;
        let num_codebooks = cfg.codebooks_for_bandwidth(6.0)?;
        let mut info = Info {
            model: case.kind,
            table_hash: cx.hash(),
            num_codebooks,
            stride: case.stride,
            crossfade: case.crossfade,
            looped: case.looped,
            pre_skip: 0,
            page_length: case.page_length,
            audio_length: 0,
            end_trim: 0,
            length_in_header: true,
            output_gain: 0,
            tags: Vec::new(),
        };
        if case.looped {
            let (pre, post) = layout::loop_padding(rate);
            audio = layout::wrap_loop(&audio, pre, post)?;
            info.pre_skip = pre;
            info.end_trim = post;
        }
        info.audio_length = audio.len();
        let _layout: Layout = info.layout()?;
        let params = EncodeParams {
            segmenting: info.segmenting(),
            ..EncodeParams::stock(num_codebooks)
        };
        let frames = model.encode_with(&audio, &params)?;
        let bytes = pico::write(&cx, &info, &frames)?;
        let raw = model.decode_with(&frames, audio.len(), info.segmenting())?;
        let mut trimmer = Trimmer::new(info.pre_skip, len, case.looped, rate, channels)?;
        let whole = trimmer.push(&raw)?;
        trimmer.finish()?;
        assert_eq!(whole.len(), len);
        let starts = [0, 1, len / 3, len / 2 + 7, len - 1];
        for (start, max_units) in starts
            .iter()
            .flat_map(|&s| [1, 2, 3, 100].map(move |u| (s, u)))
        {
            let mut stream = Stream::new(Net::Encodec(model), &bytes, None, &tables, start)?;
            let mut covered = start;
            let mut chunks = 0;
            let mut mismatches = 0;
            while let Some(chunk) = stream.decode_units(max_units)? {
                assert_eq!(chunk.offset, covered, "chunks must be contiguous");
                for c in 0..channels {
                    for t in 0..chunk.length {
                        let want = whole.data()[(chunk.offset + t) * channels + c];
                        if chunk.planar[c * chunk.length + t].to_bits() != want.to_bits() {
                            mismatches += 1;
                        }
                    }
                }
                covered += chunk.length;
                chunks += 1;
            }
            assert_eq!(covered, len, "start {start} max_units {max_units}");
            assert_eq!(stream.player.units_done(), stream.player.unit_count());
            assert!(
                start > 0 || max_units > 2 || chunks > 1,
                "max_units {max_units} should give several chunks"
            );
            assert_eq!(mismatches, 0, "start {start} max_units {max_units}");
        }
        check_codes_only(&bytes, &tables, &frames)?;
        check_code_seeks(model, &bytes, &tables, &frames, &whole)
    }

    /// The codes-only paths (whole file and page at a time) give the encoder's codes.
    fn check_codes_only(bytes: &[u8], tables: &Tables, frames: &[EncodedFrame]) -> Result<()> {
        let all: Vec<u16> = frames
            .iter()
            .flat_map(|f| f.codes.iter().copied())
            .collect();
        assert_eq!(codes_of(bytes, tables)?.values, all);
        let mut reader = CodePages::open(bytes, tables, 0)?;
        let mut paged = Vec::new();
        let mut count = 0;
        while let Some(page) = reader.next_page()? {
            paged.extend(page.values);
            count += 1;
        }
        assert_eq!(count, reader.page_count());
        assert_eq!(paged, all);
        Ok(())
    }

    /// A reader started at a playable sample gives the encoder's codes from
    /// the plan's first segment on, and a plan that matches the library's.
    fn check_code_seeks(
        model: &Encodec,
        bytes: &[u8],
        tables: &Tables,
        frames: &[EncodedFrame],
        whole: &Seq,
    ) -> Result<()> {
        let len = whole.len();
        let channels = whole.channels();
        let rate = model.config().sampling_rate;
        let stream = pico::Stream::parse(bytes)?;
        let strided = stream.info.stride.is_some() && !stream.info.looped;
        let mut later_start = false;
        for start in [0, 1, 2425, 2426, len / 3, len / 2 + 7, len - 1] {
            let mut reader = CodePages::open(bytes, tables, start)?;
            let plan: serde_json::Value = serde_json::from_str(&reader.plan)?;
            let pre_roll = start.min(limiter::LOOKBACK);
            let seek = player::encodec_seek(&stream, start - pre_roll)?;
            assert_eq!(plan["preRoll"], pre_roll);
            assert_eq!(plan["firstSegment"], seek.first_segment);
            assert_eq!(plan["rawStart"], seek.raw_start);
            assert_eq!(plan["trimPreSkip"], seek.trim_pre_skip);
            assert_eq!(plan["trimLength"], seek.trim_length);
            assert_eq!(plan["trimLoop"], seek.trim_looped);
            assert_eq!(plan["drop"], seek.drop);
            later_start |= seek.first_segment > 0;
            let want: Vec<u16> = frames
                .iter()
                .skip(seek.first_segment)
                .flat_map(|f| f.codes.iter().copied())
                .collect();
            let want_scales: Vec<f32> = frames
                .iter()
                .skip(seek.first_segment)
                .filter_map(|f| f.scale)
                .collect();
            let (mut got, mut scales) = (Vec::new(), Vec::new());
            let mut pages = 0;
            while let Some(page) = reader.next_page()? {
                got.extend(page.values);
                scales.extend(page.scales);
                pages += 1;
            }
            assert_eq!(got, want, "start {start}");
            assert_eq!(scales, want_scales, "start {start}");
            assert_eq!(pages, reader.page_count(), "start {start}");
            // The samples the plan describes, decoded from those codes, are
            // the whole decode from the start sample on.
            if stream.info.stride.is_some() {
                let mut segments = Vec::new();
                let mut at = 0;
                let mut scales = want_scales.iter();
                for &n in &stream.segment_frames[seek.first_segment..] {
                    let count = n * stream.info.num_codebooks;
                    segments.push(EncodedFrame {
                        scale: scales.next().copied(),
                        num_codebooks: stream.info.num_codebooks,
                        codes: got[at..at + count].to_vec(),
                    });
                    at += count;
                }
                let raw_length = stream.info.audio_length - seek.raw_start;
                let mut acc = model.overlap_add_with(stream.info.segmenting())?;
                let mut parts = Vec::new();
                for segment in &model.decode_segments(&segments)? {
                    parts.push(acc.push(segment)?);
                }
                parts.push(acc.finish(raw_length)?);
                let raw = Seq::concat(parts)?;
                let mut cut = Trimmer::new(
                    seek.trim_pre_skip,
                    seek.trim_length,
                    seek.trim_looped,
                    rate,
                    channels,
                )?;
                let kept = cut.push(&raw)?;
                cut.finish()?;
                let kept = kept.slice_rows(seek.drop.min(kept.len()), kept.len());
                let mut gate = limiter::Limiter::new(channels);
                let limited = Seq::concat(vec![gate.push(&kept)?, gate.finish()?])?;
                let out = limited.slice_rows(pre_roll, limited.len());
                assert_eq!(out.len(), len - start, "start {start}");
                let same = out
                    .data()
                    .iter()
                    .zip(&whole.data()[start * channels..])
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "start {start}: decoded samples differ");
            }
        }
        assert!(!strided || later_start, "no start began at a later segment");
        assert!(CodePages::open(bytes, tables, len).is_err());
        Ok(())
    }

    #[test]
    fn stereo_stream_is_bit_exact() -> Result<()> {
        streams_like_whole_decode(&STOCK48)
    }

    #[test]
    fn stereo_stream_with_long_pages_is_bit_exact() -> Result<()> {
        streams_like_whole_decode(&Case {
            page_length: 2,
            seconds: 5.2,
            ..STOCK48
        })
    }

    #[test]
    fn mono_stream_is_bit_exact() -> Result<()> {
        streams_like_whole_decode(&Case {
            kind: ModelKind::Mono24k,
            stride: None,
            page_length: 75,
            ..STOCK48
        })
    }

    #[test]
    fn strided_edge_loop_stream_is_bit_exact() -> Result<()> {
        streams_like_whole_decode(&Case {
            seconds: 3.2,
            stride: Some(44_800),
            crossfade: Crossfade::EdgeAvoiding,
            looped: true,
            ..STOCK48
        })
    }

    #[test]
    fn strided_edge_stream_seeks_bit_exact() -> Result<()> {
        streams_like_whole_decode(&Case {
            seconds: 4.4,
            stride: Some(44_800),
            crossfade: Crossfade::EdgeAvoiding,
            page_length: 2,
            ..STOCK48
        })
    }

    #[test]
    fn mono_loop_stream_is_bit_exact() -> Result<()> {
        streams_like_whole_decode(&Case {
            kind: ModelKind::Mono24k,
            seconds: 2.5,
            stride: None,
            looped: true,
            page_length: 75,
            ..STOCK48
        })
    }

    /// The HQ decoder builds by its name and reads DAC's own codebooks, the
    /// quantiser's: HQ files name their code space, not a decoder.
    #[test]
    fn hq_decoder_builds_by_its_name() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let weights = std::fs::read(root.join("tests/data/vocos_tiny.safetensors"))?;
        let config = std::fs::read_to_string(root.join("tests/data/vocos_tiny.json"))?;
        let decoder = Decoder::build(vocos::NAME, &config, &Weights::from_bytes(&weights)?)?;
        assert_eq!(decoder.name(), "dac44_vocos");
        assert_eq!(decoder.model(), HQ_MODEL);
        let Net::Hq(hq) = decoder.net else {
            bail!("dac44_vocos built an EnCodec decoder");
        };
        let quantizer = dac::DacQuantizer::load(&root.join("weights/dac44_quantizer.safetensors"))?;
        assert_eq!(hq.codebook_hash(), quantizer.codebook_hash());
        Ok(())
    }

    /// An HQ parametric stereo file through the bindings: the header, the
    /// tables, the streamed decode (equal to the library's whole-stream
    /// decode) and the refusals. The decoder is the small Vocos fixture.
    #[test]
    #[expect(clippy::too_many_lines, reason = "one walk through the bindings")]
    fn hq_stream_decodes_through_the_bindings() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let weights = std::fs::read(root.join("tests/data/vocos_tiny.safetensors"))?;
        let config = std::fs::read_to_string(root.join("tests/data/vocos_tiny.json"))?;
        let table_bytes = std::fs::read(root.join("models/cx2_dac44.ecxm"))?;
        let decoder = Decoder::build(vocos::NAME, &config, &Weights::from_bytes(&weights)?)?;
        let mut tables = Tables::new();
        let hash = tables.add_table(&table_bytes)?;
        let table = HqModel::from_table(&table_bytes)?;
        assert_eq!(hash, format!("{:016x}", table.hash()));
        assert!(tables.has(&hash));
        let Net::Hq(hq) = decoder.net else {
            bail!("dac44_vocos built an EnCodec decoder");
        };
        let cfg = picotone::pstereo::Config::DEFAULT;
        let frames = 170;
        let info = DacInfo {
            codebook_hash: hq.codebook_hash(),
            table_hash: table.hash(),
            layout: ChannelLayout::Parametric(cfg),
            codebooks: vec![9],
            looped: false,
            pre_skip: 700,
            page_length: pico::DEFAULT_PAGE_FRAMES,
            audio_length: frames * dac::HOP - 33,
            end_trim: 900,
            length_in_header: false,
            output_gain: 0,
            tags: Vec::new(),
        };
        let mut state = 5_u32;
        let codes: Vec<u16> = (0..info.frames() * 9)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                u16::try_from(state >> 22).unwrap_or(0)
            })
            .collect();
        let n = info.frames() * dac::HOP;
        #[expect(clippy::cast_precision_loss, reason = "test signal")]
        let left: Vec<f32> = (0..n).map(|i| (i as f32 * 0.03).sin() * 0.5).collect();
        let right: Vec<f32> = left.iter().map(|v| v * 0.25).collect();
        let spans = info.pages();
        let params = picotone::pstereo::analyse(&left, &right, &spans, cfg);
        let pages = picotone::pstereo::write_pages(&params, &spans, cfg);
        let bytes =
            pico::write_dac_parametric(&info, &table, std::slice::from_ref(&codes), &pages)?;

        let header = header_json(&bytes)?;
        assert_eq!(header["model"], HQ_MODEL);
        assert_eq!(header["channels"], 2);
        assert_eq!(header["sampleRate"], 44_100);
        assert_eq!(header["layout"], "parametric");
        assert_eq!(header["audioLength"], info.playable_samples());
        assert!(codes_of(&bytes, &tables).is_err());
        assert!(CodePages::open(&bytes, &tables, 0).is_err());

        let whole = HqStream::new(DacStream::parse(&bytes)?, &table, hq, 0)?.decode_rest()?;
        let total = info.playable_samples();
        assert_eq!(whole.len(), total);
        for start in [0, total / 3] {
            let mut stream = Stream::new(decoder.net, &bytes, None, &tables, start)?;
            assert_eq!((stream.channels(), stream.sample_rate()), (2, 44_100));
            let mut covered = start;
            while let Some(chunk) = stream.decode_units(1)? {
                assert_eq!(chunk.offset, covered);
                for c in 0..2 {
                    for t in 0..chunk.length {
                        let want = whole.data()[(chunk.offset + t) * 2 + c];
                        assert_eq!(chunk.planar[c * chunk.length + t].to_bits(), want.to_bits());
                    }
                }
                covered += chunk.length;
            }
            assert_eq!(covered, total);
            assert_eq!(stream.player.units_done(), stream.player.unit_count());
            assert!(stream.cx2_ms() > 0.0 && stream.network_ms() > 0.0);
        }
        // The same file with the network outside: `HqSplitStream` fed by the
        // library's own head outputs.
        let tensors = Weights::from_bytes(&weights)?;
        let books = tensors.get("codebooks", &[16, 1024, 8])?;
        let vocos = VocosDecoder::from_weights(&tensors)?;
        let net = HqNet::create(&books, vocos.receptive_field(), false)?;
        assert_eq!(net.codebook_hash(), format!("{:016x}", hq.codebook_hash()));
        assert!(HqNet::create(&books[1..], 29, false).is_err());
        for start in [0, total / 3] {
            for max_frames in [80, 37] {
                let mut stream = HqSplitStream::open(&net, &bytes, None, &tables, start, false)?;
                assert_eq!((stream.channels(), stream.player.coded_channels()), (2, 1));
                assert_eq!(stream.player.sample_rate(), 44_100);
                let mut covered = start;
                let mut check = |chunk: Option<Chunk>| {
                    let Some(chunk) = chunk else {
                        return;
                    };
                    assert_eq!(chunk.offset, covered, "chunks must be contiguous");
                    for c in 0..2 {
                        for t in 0..chunk.length {
                            let want = whole.data()[(chunk.offset + t) * 2 + c];
                            assert_eq!(
                                chunk.planar[c * chunk.length + t].to_bits(),
                                want.to_bits()
                            );
                        }
                    }
                    covered += chunk.length;
                };
                // A first window of `first_frames` already gives audio.
                let mut first = true;
                while let Some(window) = stream.next_window(if first {
                    stream.player.first_frames()
                } else {
                    max_frames
                })? {
                    let n = usize::try_from(window.codebooks[0])?;
                    assert_eq!((window.codebooks.len(), n), (1, 9));
                    assert_eq!(window.input.len(), window.frames * 144);
                    assert_eq!(window.post_filter, [0]);
                    let codes = &codes[window.start * n..(window.start + window.frames) * n];
                    let (head, gains) = vocos.head_outputs(codes, n)?;
                    assert!(gains.is_none());
                    // Wrong lengths are refused and leave the window waiting.
                    assert!(stream.push_output(&head[1..], &[]).is_err());
                    assert!(stream.push_output(&head, &[0.0]).is_err());
                    let chunk = stream.push_output(&head, &[])?;
                    assert!(!first || chunk.is_some(), "first window gave no audio");
                    first = false;
                    check(chunk);
                }
                assert!(stream.push_output(&[], &[]).is_err());
                while let Some(chunk) = stream.player.finish()? {
                    check(Some(planar_chunk(chunk.offset, &chunk.audio)));
                }
                assert_eq!(covered, total, "start {start} max_frames {max_frames}");
                assert_eq!(stream.frames_done(), stream.frame_count());
            }
        }
        // An EnCodec decoder refuses the file.
        let model: &'static Encodec =
            Box::leak(Box::new(ModelKind::Stereo48k.load(&root.join("weights"))?));
        assert!(Stream::new(Net::Encodec(model), &bytes, None, &tables, 0).is_err());
        Ok(())
    }

    /// `bytes` through `HqSplitStream` from `start`, the network being the
    /// library's own `head_outputs` per channel; the interleaved samples.
    /// With `helpers`, the pages come from `HqPages` (`supplyPage`) and the
    /// synthesis from `HqRender` (`pushSignals`), as in the helper workers.
    fn split_decode(
        vocos: &VocosDecoder,
        net: &HqNet,
        (bytes, tables): (&[u8], &Tables),
        (start, max_frames, helpers): (usize, usize, bool),
        flags: &[bool],
    ) -> Result<Vec<f32>> {
        let js = |_: JsError| anyhow::anyhow!("a wasm call failed");
        let pages = HqPages::new(bytes, None, tables).map_err(js)?;
        let mut render = HqRender::new().map_err(js)?;
        let all = DacStream::parse(bytes)?.decode_all(&HqModel::from_table(&std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/cx2_dac44.ecxm"),
        )?)?)?;
        let mut stream = HqSplitStream::open(net, bytes, None, tables, start, false)?;
        let mut out = Vec::new();
        let mut at = start;
        let mut take = |chunk: Chunk| {
            assert_eq!(chunk.offset, at, "chunks must be contiguous");
            at += chunk.length;
            for t in 0..chunk.length {
                for c in 0..chunk.channels {
                    out.push(chunk.planar[c * chunk.length + t]);
                }
            }
        };
        let mut first = true;
        loop {
            let frames = if first {
                stream.player.first_frames()
            } else {
                max_frames
            };
            if helpers {
                let range = stream.pages_for(frames);
                assert!(range[1] as usize <= stream.page_count());
                for index in range[0]..range[1] {
                    let index = usize::try_from(index)?;
                    stream
                        .supply_page(index, &pages.decode(index).map_err(js)?)
                        .map_err(js)?;
                }
            }
            let Some(window) = stream.next_window(frames)? else {
                break;
            };
            let want: Vec<u8> = flags.iter().map(|&f| u8::from(f)).collect();
            assert_eq!(window.post_filter, want);
            let (mut head, mut gains) = (Vec::new(), Vec::new());
            for (c, channel) in all.iter().enumerate() {
                let n = usize::try_from(window.codebooks[c])?;
                let codes = &channel[window.start * n..(window.start + window.frames) * n];
                let (h, g) = vocos.head_outputs(codes, n)?;
                if helpers {
                    let (from, to) = (window.cut_from(), window.cut_to());
                    let g = g.map(Vec::into_boxed_slice);
                    head.extend(render.render(&h, g, from, to).map_err(js)?);
                } else {
                    head.extend(h);
                    gains.extend(g.unwrap_or_default());
                }
            }
            let chunk = if helpers {
                stream.push_signals(&head).map_err(js)?
            } else {
                stream.push_output(&head, &gains)?
            };
            // A start at the file's last sample waits for `finish`.
            assert!(
                !first || start + 1 == stream.audio_length() || chunk.is_some(),
                "first window of {} frames gave no audio at start {start}, flags {flags:?}",
                window.frames
            );
            first = false;
            chunk.into_iter().for_each(&mut take);
        }
        while let Some(chunk) = stream.player.finish()? {
            take(planar_chunk(chunk.offset, &chunk.audio));
        }
        assert_eq!(at, stream.audio_length());
        Ok(out)
    }

    /// Files whose channels differ in post-filter (mid/side 9+4) or in
    /// gains (left/right 3+5, which also runs the declicker and so its
    /// pre-roll on seeks) through `HqSplitStream`, with and without the
    /// helpers' `HqPages` and `HqRender`: equal to `Player` bit for bit, so a
    /// swap of the gains channels fails.
    #[test]
    fn hq_split_stream_with_post_filter_and_declicker_equals_the_player() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let weights = std::fs::read(root.join("tests/data/vocos_tiny_pf.safetensors"))?;
        let tensors = Weights::from_bytes(&weights)?;
        let vocos: &'static VocosDecoder =
            Box::leak(Box::new(VocosDecoder::from_weights(&tensors)?));
        assert!(vocos.has_post_filter());
        let books = tensors.get("codebooks", &[16, 1024, 8])?;
        let net = HqNet::create(&books, vocos.receptive_field(), true)?;
        let table_bytes = std::fs::read(root.join("models/cx2_dac44.ecxm"))?;
        let table = HqModel::from_table(&table_bytes)?;
        let mut tables = Tables::new();
        let _hash = tables.add_table(&table_bytes)?;
        for (layout, counts, flags) in [
            (ChannelLayout::MidSide, vec![9, 4], [false, true]),
            (ChannelLayout::LeftRight, vec![3, 5], [true, true]),
        ] {
            let info = DacInfo {
                codebook_hash: vocos.codebook_hash(),
                table_hash: table.hash(),
                layout,
                codebooks: counts.clone(),
                looped: false,
                pre_skip: 300,
                page_length: pico::DEFAULT_PAGE_FRAMES,
                audio_length: 230 * dac::HOP,
                end_trim: 0,
                length_in_header: true,
                output_gain: 0,
                tags: Vec::new(),
            };
            let mut state = 11_u32;
            let codes: Vec<Vec<u16>> = counts
                .iter()
                .map(|&n| {
                    (0..info.frames() * n)
                        .map(|_| {
                            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            u16::try_from(state >> 22).unwrap_or(0)
                        })
                        .collect()
                })
                .collect();
            let bytes = pico::write_dac_parametric(&info, &table, &codes, &[])?;
            let total = info.playable_samples();
            for start in [0, 2426, 44_100, total - 1] {
                let mut player =
                    Player::open(Net::Hq(vocos), &bytes, None, &tables.inner, start, now_ms)?;
                let mut want = Vec::new();
                while let Some(chunk) = player.decode_units(1)? {
                    want.extend_from_slice(chunk.audio.data());
                }
                for (max_frames, helpers) in [(80, false), (41, false), (80, true), (41, true)] {
                    let got = split_decode(
                        vocos,
                        &net,
                        (&bytes, &tables),
                        (start, max_frames, helpers),
                        &flags,
                    )?;
                    assert_eq!(got.len(), want.len(), "{counts:?} start {start}");
                    assert!(
                        got.iter()
                            .zip(&want)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{counts:?} start {start} max_frames {max_frames} helpers {helpers}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_missing_table_is_a_clear_error() -> Result<()> {
        let tables = Tables::new();
        let info = Info {
            model: ModelKind::Stereo48k,
            table_hash: 7,
            num_codebooks: 2,
            stride: Some(47_520),
            crossfade: Crossfade::Triangle,
            looped: false,
            pre_skip: 0,
            page_length: 1,
            audio_length: 10,
            end_trim: 0,
            length_in_header: true,
            output_gain: 0,
            tags: Vec::new(),
        };
        match tables.inner.for_stream(&info) {
            Ok(_) => anyhow::bail!("a table was found in an empty set"),
            Err(error) => assert!(format!("{error}").contains("not loaded")),
        }
        Ok(())
    }
}
