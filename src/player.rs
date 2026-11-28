//! Playback of `.pico` files a few units at a time, for players that start
//! before the whole file is decoded and seek: the WebAssembly decoder and the
//! native player plugin.
//!
//! A [`Tables`] holds the cx2 entropy tables, found by the hash a stream
//! stores. A [`Net`] is one decoder network: a decoder-only EnCodec model, or
//! an HQ decoder of DAC 44 kHz codes. [`Player::open`] parses a file (and an
//! HQ file's `.picol` layer), and [`Player::decode_units`] decodes the next
//! part, returning only samples that later input can no longer change.
//!
//! Segmented models (`encodec_48khz`) decode each segment with
//! [`Encodec::decode_segment`] and stitch them with [`OverlapAdd`]; causal
//! models (`encodec_24khz`) run a [`StreamDecoder`] over the codes; HQ files
//! run through [`HqStream`], and at one to five codebooks through the
//! [`Declicker`]. The decoded audio then goes through the [`Limiter`]. Every
//! way, the output equals a whole-file decode bit for bit (a seek starts
//! decoding [`limiter::LOOKBACK`] samples early for the limiter, plus
//! [`declick::LOOKBACK`] when the declicker runs), and memory depends on the
//! chunk size, not the file length.
//!
//! A [`SplitPlayer`] plays an HQ file whose network runs outside the library
//! (the WebGPU decoder): it gives each window's network input and takes the
//! network's raw output back; everything else is [`Player`]'s own code.
//! [`encodec_seek`] is the EnCodec seek arithmetic, for an EnCodec decoder
//! outside the library.

use std::collections::VecDeque;

use anyhow::{Context as _, Result, bail, ensure};

use crate::ModelKind;
use crate::cx2::{self, hq::HqModel};
use crate::dac::{self, HOP};
use crate::declick::{self, Declicker};
use crate::hqstream::{Context, HqDecoder, HqStream, Plan};
use crate::layout::Trimmer;
use crate::limiter::{self, Limiter};
use crate::model::{Encodec, EncodedFrame, OverlapAdd, StreamDecoder};
use crate::nn::Seq;
use crate::pico::{self, Codec, DacInfo, DacStream, Info};
use crate::vocos::{POST_FILTER_MAX_Q, RenderScratch, Synthesis};

/// Name of the HQ code space in headers (`model`), whatever decodes it.
pub const HQ_MODEL: &str = "dac44";

/// Milliseconds from an arbitrary origin, for the decode-time statistics.
pub type Clock = fn() -> f64;

/// A [`Clock`] that does not time (always 0).
#[must_use]
pub const fn no_clock() -> f64 {
    0.0
}

/// The cx2 entropy tables a page can decode with, keyed by their hash:
/// EnCodec tables (`ECXM` version 5) and HQ tables (`ECXH`).
///
/// Tables are leaked to `'static` when added (players borrow them for as long
/// as they run), so add each once per process.
#[derive(Debug, Default)]
pub struct Tables {
    list: Vec<&'static cx2::Model>,
    hq: Vec<&'static HqModel>,
}

impl Tables {
    /// An empty set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a self-contained (version 5) `.ecxm` table or an HQ table and
    /// returns its hash. Adding a table twice keeps one copy.
    ///
    /// # Errors
    /// Fails when the bytes are not a valid table of either kind.
    pub fn add(&mut self, table: &[u8]) -> Result<u64> {
        if let Some(hash) = cx2::hq::table_hash(table) {
            if self.find_hq(hash).is_none() {
                let model = HqModel::from_table(table)?;
                self.hq.push(Box::leak(Box::new(model)));
            }
            return Ok(hash);
        }
        let hash = cx2::model::self_contained_hash(table)
            .context("not a self-contained (version 5) cx2 table or an HQ table")?;
        if self.find(hash).is_none() {
            let model = cx2::Model::from_table(table)?;
            self.list.push(Box::leak(Box::new(model)));
        }
        Ok(hash)
    }

    /// Whether the table with this hash is loaded.
    #[must_use]
    pub fn has(&self, hash: u64) -> bool {
        self.find(hash).is_some() || self.find_hq(hash).is_some()
    }

    /// The EnCodec table with this hash.
    #[must_use]
    pub fn find(&self, hash: u64) -> Option<&'static cx2::Model> {
        self.list.iter().copied().find(|t| t.hash() == hash)
    }

    /// The HQ table with this hash.
    #[must_use]
    pub fn find_hq(&self, hash: u64) -> Option<&'static HqModel> {
        self.hq.iter().copied().find(|t| t.hash() == hash)
    }

    /// The table an EnCodec stream was coded with.
    ///
    /// # Errors
    /// Fails when it is not loaded.
    pub fn for_stream(&self, info: &Info) -> Result<&'static cx2::Model> {
        self.find(info.table_hash).with_context(|| {
            format!(
                "the cx2 table {:016x} this file was coded with is not loaded",
                info.table_hash
            )
        })
    }

    /// The table an HQ stream was coded with.
    ///
    /// # Errors
    /// Fails when it is not loaded.
    pub fn for_hq_stream(&self, info: &DacInfo) -> Result<&'static HqModel> {
        self.find_hq(info.table_hash).with_context(|| {
            format!(
                "the HQ cx2 table {:016x} this file was coded with is not loaded",
                info.table_hash
            )
        })
    }
}

/// A decoder network.
#[derive(Debug, Clone, Copy)]
pub enum Net {
    /// A decoder-only EnCodec model.
    Encodec(&'static Encodec),
    /// A decoder of DAC 44 kHz codes, for HQ files.
    Hq(&'static dyn HqDecoder),
}

impl Net {
    /// The code space of the files it decodes, as headers name it: an EnCodec
    /// model's name, or [`HQ_MODEL`].
    #[must_use]
    pub fn model(&self) -> &'static str {
        match self {
            Self::Encodec(model) => model.name(),
            Self::Hq(_) => HQ_MODEL,
        }
    }
}

/// The code space a file needs, as [`Net::model`] names it.
///
/// # Errors
/// Fails when the bytes are not a `.pico` file.
pub fn file_model(bytes: &[u8]) -> Result<&'static str> {
    Ok(match pico::codec_of(bytes)? {
        Codec::Encodec(kind) => kind.name(),
        Codec::Dac44 => HQ_MODEL,
    })
}

/// Decodes an EnCodec stream's pages on demand.
#[derive(Debug)]
pub struct Pages {
    stream: pico::Stream,
    table: &'static cx2::Model,
    next: usize,
    clock: Clock,
    cx2_ms: f64,
}

impl Pages {
    /// Starts at page 0 of `stream`.
    #[must_use]
    pub const fn new(stream: pico::Stream, table: &'static cx2::Model, clock: Clock) -> Self {
        Self {
            stream,
            table,
            next: 0,
            clock,
            cx2_ms: 0.0,
        }
    }

    /// Makes page `page` the next one read (a seek: see [`encodec_seek`]);
    /// past the last page, nothing is left to read.
    pub fn start_at(&mut self, page: usize) {
        self.next = page.min(self.stream.pages.len());
    }

    /// The stream being read.
    #[must_use]
    pub const fn stream(&self) -> &pico::Stream {
        &self.stream
    }

    /// Milliseconds spent in the cx2 decode so far.
    #[must_use]
    pub const fn cx2_ms(&self) -> f64 {
        self.cx2_ms
    }

    /// The next page's segments (causal model: its frames), or `None` at the
    /// end.
    ///
    /// # Errors
    /// Fails when the page is damaged or missing.
    pub fn next_page(&mut self) -> Result<Option<Vec<EncodedFrame>>> {
        if self.next == self.stream.pages.len() {
            return Ok(None);
        }
        let start = (self.clock)();
        let frames = self.stream.decode_page(self.table, self.next)?;
        self.cx2_ms += (self.clock)() - start;
        self.next += 1;
        Ok(Some(frames))
    }
}

/// Final decoded samples from playable sample `offset` on, interleaved.
#[derive(Debug)]
pub struct Chunk {
    /// First sample, per channel, from the start of the playable audio.
    pub offset: usize,
    /// The samples, `[sample][channel]`.
    pub audio: Seq,
}

/// A `.pico` file being decoded a few units at a time.
///
/// A unit is one coded segment (about 1 s) for segmented models, one second of
/// latent frames for causal models, and one page of frames (80 by default,
/// 0.93 s) for HQ files.
#[derive(Debug)]
pub struct Player {
    inner: Inner,
    model: &'static str,
    sample_rate: usize,
    channels: usize,
    audio_length: usize,
    looped: bool,
    num_codebooks: usize,
    layered: bool,
    /// The declicker (HQ, low tiers) and the limiter.
    post: Post,
    clock: Clock,
    cx2_ms: f64,
    network_ms: f64,
}

/// The decode behind a [`Player`].
#[derive(Debug)]
enum Inner {
    Encodec(Box<EncodecStream>),
    Hq(Box<HqStream<'static>>),
}

impl Player {
    /// Parses `bytes` (and, for an HQ file, its enhancement layer `layer`)
    /// for network `net`; the first returned sample is playable sample
    /// `start_sample`. Decoding starts [`limiter::LOOKBACK`] samples before
    /// it, for the limiter: the 48 kHz model at the segment that sample needs
    /// and HQ files a few frames before it; the causal 24 kHz model and loops
    /// decode from the start and drop what comes before.
    ///
    /// # Errors
    /// Fails when the file is malformed or truncated, needs another model, is
    /// coded with a table `tables` lacks, or `start_sample` is past the end;
    /// also when `layer` is given for an EnCodec file, is not this file's, or
    /// any of its pages is damaged or missing (the caller then opens the file
    /// alone).
    pub fn open(
        net: Net,
        bytes: &[u8],
        layer: Option<&[u8]>,
        tables: &Tables,
        start_sample: usize,
        clock: Clock,
    ) -> Result<Self> {
        let model = file_model(bytes)?;
        ensure!(
            model == net.model(),
            "this file needs model {model}, but {} is loaded",
            net.model()
        );
        let mut pre_roll = start_sample.min(limiter::LOOKBACK);
        let mut declicker = None;
        let (inner, sample_rate, channels, num_codebooks, audio_length, looped) = match net {
            Net::Encodec(encodec) => {
                ensure!(layer.is_none(), "only HQ files have enhancement layers");
                let first = start_sample - pre_roll;
                let stream = EncodecStream::new(encodec, bytes, tables, first, clock)?;
                ensure!(
                    start_sample < stream.info.playable_samples(),
                    "start sample {start_sample} is past the end"
                );
                let (rate, channels) = match stream.info.model {
                    ModelKind::Mono24k => (24_000, 1),
                    ModelKind::Stereo48k => (48_000, 2),
                };
                let info = &stream.info;
                let facts = (
                    rate,
                    channels,
                    info.num_codebooks,
                    info.playable_samples(),
                    info.looped,
                );
                (
                    Inner::Encodec(Box::new(stream)),
                    facts.0,
                    facts.1,
                    facts.2,
                    facts.3,
                    facts.4,
                )
            }
            Net::Hq(decoder) => {
                let hq = hq_open(decoder, bytes, layer, tables, start_sample, false)?;
                pre_roll = hq.pre_roll;
                declicker = hq.declicker;
                (
                    Inner::Hq(Box::new(hq.stream)),
                    usize::try_from(dac::SAMPLE_RATE)?,
                    hq.channels,
                    hq.num_codebooks,
                    hq.audio_length,
                    hq.looped,
                )
            }
        };
        Ok(Self {
            inner,
            model,
            sample_rate,
            channels,
            audio_length,
            looped,
            num_codebooks,
            layered: layer.is_some(),
            post: Post::new(channels, declicker, true, pre_roll, start_sample),
            clock,
            cx2_ms: 0.0,
            network_ms: 0.0,
        })
    }

    /// Decodes up to `max_units` more units and returns the samples that
    /// became final, or `None` once the whole file has been returned. A
    /// returned chunk is never empty.
    ///
    /// # Errors
    /// Fails when a page is damaged or the codes do not fit the network.
    pub fn decode_units(&mut self, max_units: usize) -> Result<Option<Chunk>> {
        loop {
            if self.post.finished {
                return Ok(None);
            }
            let raw = self.decode_raw(max_units)?;
            let start = (self.clock)();
            let chunk = match &raw {
                Some(chunk) => self.post.push(&chunk.audio)?,
                None => self.post.finish()?,
            };
            drop(raw);
            self.network_ms += (self.clock)() - start;
            if chunk.is_some() {
                return Ok(chunk);
            }
        }
    }

    /// The decoder's samples before the limiter: up to `max_units` more
    /// units, or `None` at the end.
    fn decode_raw(&mut self, max_units: usize) -> Result<Option<Chunk>> {
        let start = (self.clock)();
        match &mut self.inner {
            Inner::Encodec(s) => {
                let before = s.pages.cx2_ms();
                let chunk = s.decode_units(max_units)?;
                let cx2 = s.pages.cx2_ms() - before;
                self.cx2_ms += cx2;
                self.network_ms += (self.clock)() - start - cx2;
                Ok(chunk)
            }
            Inner::Hq(s) => {
                s.fetch(max_units)?;
                let fetched = (self.clock)();
                let part = s.decode_next(max_units)?;
                self.cx2_ms += fetched - start;
                self.network_ms += (self.clock)() - fetched;
                Ok(part.map(|(offset, audio)| Chunk { offset, audio }))
            }
        }
    }

    /// The file's code space, as [`Net::model`] names it.
    #[must_use]
    pub const fn model(&self) -> &'static str {
        self.model
    }

    /// Output sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    /// Output channel count.
    #[must_use]
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// Audio length in samples per channel, after the pre-skip and end trim.
    #[must_use]
    pub const fn audio_length(&self) -> usize {
        self.audio_length
    }

    /// Whether the file is a seamless loop.
    #[must_use]
    pub const fn is_loop(&self) -> bool {
        self.looped
    }

    /// Codebooks per latent frame; for HQ files the largest count of any
    /// coded channel (with the layer, when one is attached).
    #[must_use]
    pub const fn num_codebooks(&self) -> usize {
        self.num_codebooks
    }

    /// Whether an enhancement layer is attached.
    #[must_use]
    pub const fn is_layered(&self) -> bool {
        self.layered
    }

    /// Milliseconds the cx2 (entropy) decode has taken so far.
    #[must_use]
    pub const fn cx2_ms(&self) -> f64 {
        self.cx2_ms
    }

    /// Milliseconds everything else (the network, stereo, trim) has taken.
    #[must_use]
    pub const fn network_ms(&self) -> f64 {
        self.network_ms
    }

    /// Units this player decodes.
    #[must_use]
    pub const fn unit_count(&self) -> usize {
        match &self.inner {
            Inner::Encodec(s) => s.unit_count(),
            Inner::Hq(s) => s.unit_count(),
        }
    }

    /// Units decoded so far.
    #[must_use]
    pub const fn units_done(&self) -> usize {
        match &self.inner {
            Inner::Encodec(s) => s.units_done(),
            Inner::Hq(s) => s.units_done(),
        }
    }
}

/// How an EnCodec stream turns codes into audio.
#[derive(Debug)]
enum Source {
    /// Normalised segments, decoded one by one and overlap-added.
    Segmented {
        /// Decoded segments not yet run through the network.
        queue: VecDeque<EncodedFrame>,
        /// Segments to drop from the first page (a seek into the page).
        skip: usize,
        /// Segments run through the network so far, counted from `first`.
        done: usize,
        /// Segments from the first decoded one to the end.
        count: usize,
        overlap: Option<OverlapAdd>,
    },
    /// One causal stream of latent frames.
    Causal {
        /// Codes decoded but not yet pushed, frame-major.
        codes: Vec<u16>,
        num_codebooks: usize,
        /// Latent frames per unit (one second).
        unit_frames: usize,
        /// Latent frames in the file.
        total: usize,
        /// Latent frames pushed so far.
        next: usize,
        decoder: Option<StreamDecoder<'static>>,
    },
}

/// An EnCodec `.pico` file being decoded a few units at a time.
#[derive(Debug)]
struct EncodecStream {
    model: &'static Encodec,
    info: Info,
    pages: Pages,
    source: Source,
    /// Removes the pre-skip and end trim and joins loops.
    trimmer: Option<Trimmer>,
    /// Coded samples the raw output stops at, counted from its first sample.
    raw_length: usize,
    /// Trimmed samples still to drop before the first returned one.
    drop: usize,
    /// Playable sample the next returned chunk starts at.
    emitted: usize,
}

impl EncodecStream {
    fn new(
        model: &'static Encodec,
        bytes: &[u8],
        tables: &Tables,
        start_sample: usize,
        clock: Clock,
    ) -> Result<Self> {
        let stream = pico::Stream::parse(bytes)?;
        let info = stream.info.clone();
        ensure!(
            info.model.name() == model.name(),
            "this file needs model {}, but {} is loaded",
            info.model.name(),
            model.name()
        );
        let seek = encodec_seek(&stream, start_sample)?;
        let table = tables.for_stream(&info)?;
        let cfg = model.config();
        let rate = cfg.sampling_rate;
        let channels = cfg.audio_channels;
        let trimmer = Trimmer::new(
            seek.trim_pre_skip,
            seek.trim_length,
            seek.trim_looped,
            rate,
            channels,
        )?;
        let (first_segment, raw_start) = (seek.first_segment, seek.raw_start);
        let segment_count = stream.segment_frames.len();
        let total_frames: usize = stream.segment_frames.iter().sum();
        let source = if info.stride.is_some() {
            Source::Segmented {
                queue: VecDeque::new(),
                skip: seek.skip,
                done: 0,
                count: segment_count - first_segment,
                overlap: Some(model.overlap_add_with(info.segmenting())?),
            }
        } else {
            Source::Causal {
                codes: Vec::new(),
                num_codebooks: info.num_codebooks,
                unit_frames: cfg.frame_rate().max(1),
                total: total_frames,
                next: 0,
                decoder: Some(model.stream_decoder(info.num_codebooks)?),
            }
        };
        let mut pages = Pages::new(stream, table, clock);
        pages.start_at(seek.first_page);
        Ok(Self {
            model,
            raw_length: info.audio_length - raw_start,
            info,
            pages,
            source,
            trimmer: Some(trimmer),
            drop: seek.drop,
            emitted: start_sample,
        })
    }

    /// Decodes up to `max_units` more units and trims them; `None` once
    /// everything was returned. Keeps decoding while the trim swallows
    /// everything, so a returned chunk is never empty.
    fn decode_units(&mut self, max_units: usize) -> Result<Option<Chunk>> {
        loop {
            let Some((raw, finished)) = self.decode_raw(max_units)? else {
                return Ok(None);
            };
            let trimmer = self.trimmer.as_mut().context("stream already finished")?;
            let mut audio = trimmer.push(&raw)?;
            drop(raw);
            if finished {
                self.trimmer
                    .take()
                    .context("stream already finished")?
                    .finish()?;
            }
            if self.drop > 0 {
                let cut = self.drop.min(audio.len());
                self.drop -= cut;
                audio = audio.slice_rows(cut, audio.len());
            }
            if audio.is_empty() {
                if finished {
                    return Ok(None);
                }
                continue;
            }
            let offset = self.emitted;
            self.emitted += audio.len();
            return Ok(Some(Chunk { offset, audio }));
        }
    }

    /// Units this stream decodes.
    const fn unit_count(&self) -> usize {
        match &self.source {
            Source::Segmented { count, .. } => *count,
            Source::Causal {
                total, unit_frames, ..
            } => total.div_ceil(*unit_frames),
        }
    }

    /// Units decoded so far.
    const fn units_done(&self) -> usize {
        match &self.source {
            Source::Segmented { done, .. } => *done,
            Source::Causal {
                next, unit_frames, ..
            } => next.div_ceil(*unit_frames),
        }
    }

    /// Decodes up to `max_units` more units of coded samples, untrimmed, and
    /// whether they are the last; `None` once everything was returned.
    fn decode_raw(&mut self, max_units: usize) -> Result<Option<(Seq, bool)>> {
        let max_units = max_units.max(1);
        let raw_length = self.raw_length;
        let model = self.model;
        let pages = &mut self.pages;
        let audio = match &mut self.source {
            Source::Segmented {
                queue,
                skip,
                done,
                count,
                overlap,
            } => {
                let Some(acc) = overlap.as_mut() else {
                    return Ok(None);
                };
                let want = max_units.min(*count - *done);
                while queue.len() < want {
                    let frames = pages.next_page()?.context("the stream ended early")?;
                    queue.extend(frames.into_iter().skip(*skip));
                    *skip = 0;
                }
                let batch: Vec<EncodedFrame> = queue.drain(..want).collect();
                let mut parts = Vec::with_capacity(batch.len() + 1);
                // Together: the LSTM advances all segments of the batch in
                // one pass over its weights per time step, and the pool
                // shares the convolutions of a few segments at a time.
                for segment in &model.decode_segments(&batch)? {
                    parts.push(acc.push(segment)?);
                }
                *done += want;
                if *done == *count {
                    let acc = overlap.take().context("overlap-add already finished")?;
                    parts.push(acc.finish(raw_length)?);
                }
                Seq::concat(parts)?
            }
            Source::Causal {
                codes,
                num_codebooks,
                unit_frames,
                total,
                next,
                decoder,
            } => {
                let Some(stream) = decoder.as_mut() else {
                    return Ok(None);
                };
                let nc = (*num_codebooks).max(1);
                let step = max_units.saturating_mul(*unit_frames);
                let mut parts = Vec::new();
                // The first frames are held back until the reflection padding
                // is known, so keep pushing until some audio comes out.
                loop {
                    let end = next.saturating_add(step).min(*total);
                    while codes.len() < (end - *next) * nc {
                        let frames = pages.next_page()?.context("the stream ended early")?;
                        codes.extend(frames.into_iter().flat_map(|f| f.codes));
                    }
                    let take = (end - *next) * nc;
                    let audio = stream.push(&codes[..take])?;
                    drop(codes.drain(..take));
                    *next = end;
                    let got = audio.len();
                    parts.push(audio);
                    if end == *total {
                        let stream = decoder.take().context("stream already finished")?;
                        parts.push(stream.finish(raw_length)?);
                        break;
                    }
                    if got > 0 {
                        break;
                    }
                }
                Seq::concat(parts)?
            }
        };
        let finished = match &self.source {
            Source::Segmented { overlap, .. } => overlap.is_none(),
            Source::Causal { decoder, .. } => decoder.is_none(),
        };
        Ok(Some((audio, finished)))
    }
}

/// Where the decode of an EnCodec stream starts so that its first returned
/// sample is a given playable sample, and how its output is trimmed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodecSeek {
    /// The first segment decoded (0 for the 24 kHz model and loops).
    pub first_segment: usize,
    /// The page that holds it.
    pub first_page: usize,
    /// Segments of that page before it, read and dropped.
    pub skip: usize,
    /// Coded sample the decoded output starts at: `first_segment * stride`.
    pub raw_start: usize,
    /// The trimmer's pre-skip, counted from `raw_start`.
    pub trim_pre_skip: usize,
    /// The trimmer's playable length.
    pub trim_length: usize,
    /// Whether the trimmer joins a loop.
    pub trim_looped: bool,
    /// Trimmed samples to drop before the first returned one.
    pub drop: usize,
}

/// The seek to playable sample `first` of `stream`.
///
/// The 48 kHz model starts at the first segment that sample needs; the
/// causal 24 kHz model and loops
/// (whose end blends into their start) decode from the start and drop the
/// samples before it.
///
/// # Errors
/// Fails when the stream holds no audio, `first` is past its end, or its
/// layout is invalid.
pub fn encodec_seek(stream: &pico::Stream, first: usize) -> Result<EncodecSeek> {
    let info = &stream.info;
    let playable = info.playable_samples();
    ensure!(playable > 0, "the file holds no audio");
    ensure!(
        first < playable,
        "start sample {first} is past the end ({playable} samples)"
    );
    // A seek starts at a later segment only where nothing before it matters:
    // segmented, and not a loop (a loop's end blends into its start).
    let first_segment = match (info.stride, info.looped) {
        (Some(stride), false) if first > 0 => {
            first_needed_segment(info, stride, first + info.pre_skip)?
        }
        _ => 0,
    };
    let raw_start = first_segment * info.stride.unwrap_or(0);
    let (trim_pre_skip, trim_length, trim_looped, drop) = if first_segment == 0 {
        (info.pre_skip, playable, info.looped, first)
    } else {
        (
            first + info.pre_skip - raw_start,
            playable - first,
            false,
            0,
        )
    };
    let first_page = stream
        .spans
        .iter()
        .position(|span| span.segments.contains(&first_segment))
        .context("no page holds the start segment")?;
    Ok(EncodecSeek {
        first_segment,
        first_page,
        skip: first_segment - stream.spans[first_page].segments.start,
        raw_start,
        trim_pre_skip,
        trim_length,
        trim_looped,
        drop,
    })
}

/// The first segment whose output reaches coded sample `coded_start`
/// unchanged by the segments before it: the last one that starts after the
/// previous segment ends, at or before `coded_start`.
fn first_needed_segment(info: &Info, stride: usize, coded_start: usize) -> Result<usize> {
    let layout = info.layout()?;
    let length = layout
        .segment_length()
        .context("a strided model has a segment length")?;
    let count = layout.segment_count(info.audio_length);
    // Segment j > 0 is alone from (j - 1) * stride + length on.
    let mut first = 0;
    for j in 1..count {
        if (j - 1) * stride + length <= coded_start {
            first = j;
        } else {
            break;
        }
    }
    Ok(first)
}

/// What runs after the decoder: the declicker (HQ files at low tiers), the
/// limiter, and the drop of a seek's pre-roll.
#[derive(Debug)]
struct Post {
    /// Declicks HQ decodes at low tiers, before the limiter.
    declicker: Option<Declicker>,
    /// Limits the decoded audio; `None` when nothing is limited (a raw
    /// decode) or once it has finished.
    limiter: Option<Limiter>,
    /// Limited samples still to drop: the pre-roll of a seek.
    skip: usize,
    /// Playable sample the next returned chunk starts at.
    emitted: usize,
    channels: usize,
    /// Whether [`Post::finish`] has run.
    finished: bool,
}

impl Post {
    /// The stage for `channels` channels, limiting when `limit`; the first
    /// `skip` samples are dropped and the next one is playable sample
    /// `start`.
    fn new(
        channels: usize,
        declicker: Option<Declicker>,
        limit: bool,
        skip: usize,
        start: usize,
    ) -> Self {
        Self {
            declicker,
            limiter: limit.then(|| Limiter::new(channels)),
            skip,
            emitted: start,
            channels,
            finished: false,
        }
    }

    /// Takes the decoder's next samples; the samples that became final, if
    /// any.
    fn push(&mut self, audio: &Seq) -> Result<Option<Chunk>> {
        ensure!(!self.finished, "player already finished");
        let declicked = match self.declicker.as_mut() {
            Some(d) => Some(d.push(audio)?),
            None => None,
        };
        let input = declicked.as_ref().unwrap_or(audio);
        let limited = match self.limiter.as_mut() {
            Some(limiter) => limiter.push(input)?,
            None => input.clone(),
        };
        Ok(self.emit(limited))
    }

    /// Ends the stream: the samples still held back, if any.
    fn finish(&mut self) -> Result<Option<Chunk>> {
        ensure!(!self.finished, "player already finished");
        self.finished = true;
        let mut limiter = self.limiter.take();
        let head = match self.declicker.take() {
            Some(d) => {
                let tail = d.finish()?;
                match limiter.as_mut() {
                    Some(limiter) => limiter.push(&tail)?,
                    None => tail,
                }
            }
            None => Seq::zeros(0, self.channels),
        };
        let audio = match limiter {
            Some(limiter) => Seq::concat(vec![head, limiter.finish()?])?,
            None => head,
        };
        Ok(self.emit(audio))
    }

    /// Drops what is left of the pre-roll and numbers the rest.
    fn emit(&mut self, mut audio: Seq) -> Option<Chunk> {
        if self.skip > 0 {
            let cut = self.skip.min(audio.len());
            self.skip -= cut;
            audio = audio.slice_rows(cut, audio.len());
        }
        if audio.is_empty() {
            return None;
        }
        let offset = self.emitted;
        self.emitted += audio.len();
        Some(Chunk { offset, audio })
    }
}

/// An HQ file opened for playback from a playable sample.
#[derive(Debug)]
struct HqOpen {
    stream: HqStream<'static>,
    declicker: Option<Declicker>,
    /// Samples decoded before the start sample and dropped after the limiter.
    pre_roll: usize,
    channels: usize,
    /// The largest codebook count of any coded channel, with the layer.
    num_codebooks: usize,
    audio_length: usize,
    looped: bool,
}

/// Parses an HQ file (and its enhancement layer) for a decode whose first
/// returned sample is playable sample `start_sample`: the stream starts
/// [`limiter::LOOKBACK`] samples early for the limiter, plus
/// [`declick::LOOKBACK`] when the declicker runs (one to five codebooks, the
/// layer counted). A `raw` decode runs neither and starts at `start_sample`.
fn hq_open(
    decoder: &'static dyn HqDecoder,
    bytes: &[u8],
    layer: Option<&[u8]>,
    tables: &Tables,
    start_sample: usize,
    raw: bool,
) -> Result<HqOpen> {
    let mut stream = DacStream::parse(bytes)?;
    if let Some(layer) = layer {
        stream.attach_layer(layer)?;
    }
    let table = tables.for_hq_stream(&stream.info)?;
    let info = &stream.info;
    let channels = info.layout.output_channels();
    let num_codebooks = info.codebooks.iter().copied().max().unwrap_or(0);
    let audio_length = info.playable_samples();
    let looped = info.looped;
    ensure!(
        start_sample < audio_length,
        "start sample {start_sample} is past the end ({audio_length} samples)"
    );
    let (pre_roll, declicker) = if raw {
        (0, None)
    } else if declick::applies(num_codebooks) {
        let pre_roll = start_sample.min(limiter::LOOKBACK + declick::LOOKBACK);
        let first = start_sample - pre_roll;
        let declicker = Declicker::new(channels, info.pre_skip, first + info.pre_skip);
        (pre_roll, Some(declicker))
    } else {
        (start_sample.min(limiter::LOOKBACK), None)
    };
    let stream = HqStream::new(stream, table, decoder, start_sample - pre_roll)?;
    Ok(HqOpen {
        stream,
        declicker,
        pre_roll,
        channels,
        num_codebooks,
        audio_length,
        looped,
    })
}

/// An HQ network that runs outside the library (the WebGPU decoder): it gives
/// [`SplitPlayer`] the codebooks and the context, and decodes nothing
/// itself.
#[derive(Debug, Clone)]
pub struct ExternalHq {
    /// `[codebook][entry][value]`, all 16 codebooks.
    codebooks: Vec<f32>,
    codebook_hash: u64,
    context: usize,
}

impl ExternalHq {
    /// A network that reads codes with `codebooks` (`[16][1024][8]`) and
    /// needs `context_frames` frames of context per side.
    ///
    /// # Errors
    /// Fails when `codebooks` is not 16 x 1024 x 8 values.
    pub fn new(codebooks: Vec<f32>, context_frames: usize) -> Result<Self> {
        let want = dac::CODEBOOKS * dac::CODEBOOK_SIZE * dac::CODEBOOK_DIM;
        ensure!(
            codebooks.len() == want,
            "{} codebook values; the HQ code space has {want} (16 x 1024 x 8)",
            codebooks.len()
        );
        Ok(Self {
            codebook_hash: dac::codebook_hash(&codebooks),
            codebooks,
            context: context_frames,
        })
    }

    /// The codebooks, `[codebook][entry][value]`.
    #[must_use]
    pub fn codebooks(&self) -> &[f32] {
        &self.codebooks
    }
}

impl HqDecoder for ExternalHq {
    fn name(&self) -> &'static str {
        "external"
    }

    fn codebook_hash(&self) -> u64 {
        self.codebook_hash
    }

    fn context(&self) -> Context {
        Context {
            frames: self.context,
            align: 1,
        }
    }

    fn piece(&self) -> usize {
        usize::MAX
    }

    fn decode_window(&self, _codes: &[u16], _num_codebooks: usize) -> Result<Vec<f32>> {
        bail!("this network runs outside the library: decode through a SplitPlayer")
    }
}

/// One coded channel of a [`Window`].
#[derive(Debug, Clone)]
pub struct ChannelWindow {
    /// Codebooks per frame of this channel.
    pub num_codebooks: usize,
    /// Whether the post-filter runs on it (the network has one, and one to
    /// [`POST_FILTER_MAX_Q`] codebooks).
    pub post_filter: bool,
    /// The network's folded input, `[frame][144]`.
    pub input: Vec<f32>,
}

/// The frames the network decodes next, as if they were a whole file.
#[derive(Debug, Clone)]
pub struct Window {
    /// The window's first frame, counted from the stream's start.
    pub start: usize,
    /// Frames in the window.
    pub frames: usize,
    /// Per coded channel.
    pub channels: Vec<ChannelWindow>,
}

/// An HQ file played with its network outside the library: [`Player`]'s HQ
/// path split at the network.
///
/// [`SplitPlayer::plan`] gives the next window's input;
/// [`SplitPlayer::supply`] takes the network's raw head output (and the
/// post-filter's raw gains) for it and returns the samples that became
/// final. Windows may be planned ahead and are supplied in the order they
/// were planned; once `plan` returns `None` and all are supplied,
/// [`SplitPlayer::finish`] returns the rest. The output equals [`Player`]'s
/// bit for bit when the network's output equals
/// [`crate::vocos::VocosDecoder::head_outputs`] on each window.
#[derive(Debug)]
pub struct SplitPlayer {
    net: &'static ExternalHq,
    stream: HqStream<'static>,
    post: Post,
    synthesis: Synthesis,
    scratch: RenderScratch,
    post_filter: bool,
    /// Planned windows not yet supplied, with their channels' post-filter
    /// flags.
    pending: VecDeque<(Plan, Vec<bool>)>,
    /// The first playable sample returned.
    start: usize,
    /// Whether the decode runs without the declicker and the limiter.
    raw: bool,
    channels: usize,
    audio_length: usize,
    num_codebooks: usize,
    layered: bool,
    clock: Clock,
    cx2_ms: f64,
    post_ms: f64,
}

impl SplitPlayer {
    /// Parses `bytes` (and its enhancement layer `layer`) for the network
    /// `net` (`post_filter`: whether it has a post-filter); the first returned
    /// sample is playable sample `start_sample`, as [`Player::open`]. A `raw`
    /// decode (for measurements) runs neither the declicker nor the limiter.
    ///
    /// # Errors
    /// As [`Player::open`] for an HQ file.
    #[expect(clippy::too_many_arguments, reason = "the player's whole setup")]
    pub fn open(
        net: &'static ExternalHq,
        post_filter: bool,
        bytes: &[u8],
        layer: Option<&[u8]>,
        tables: &Tables,
        start_sample: usize,
        raw: bool,
        clock: Clock,
    ) -> Result<Self> {
        let model = file_model(bytes)?;
        ensure!(
            model == HQ_MODEL,
            "this file needs model {model}, but {HQ_MODEL} is loaded"
        );
        let hq = hq_open(net, bytes, layer, tables, start_sample, raw)?;
        Ok(Self {
            net,
            post_filter,
            synthesis: Synthesis::new(4 * HOP)?,
            scratch: RenderScratch::new(),
            pending: VecDeque::new(),
            start: start_sample,
            raw,
            post: Post::new(hq.channels, hq.declicker, !raw, hq.pre_roll, start_sample),
            stream: hq.stream,
            channels: hq.channels,
            audio_length: hq.audio_length,
            num_codebooks: hq.num_codebooks,
            layered: layer.is_some(),
            clock,
            cx2_ms: 0.0,
            post_ms: 0.0,
        })
    }

    /// Plans the next window, of at most `max_frames` frames beyond its
    /// context; `None` once every frame is planned.
    ///
    /// # Errors
    /// Fails when a page is damaged or missing.
    pub fn plan(&mut self, max_frames: usize) -> Result<Option<Window>> {
        let start = (self.clock)();
        let plan = self.stream.plan(max_frames)?;
        let fetched = (self.clock)();
        self.cx2_ms += fetched - start;
        let Some(plan) = plan else {
            return Ok(None);
        };
        let (first, frames) = (plan.window.start, plan.window.len());
        let mut channels = Vec::with_capacity(self.stream.info().codebooks.len());
        for (c, &num_codebooks) in self.stream.info().codebooks.iter().enumerate() {
            let codes = self.stream.window_codes(c, &plan.window)?;
            let mut input = vec![0.0_f32; frames * dac::FOLDED_INPUT];
            dac::write_folded_input(self.net.codebooks(), codes, num_codebooks, &mut input);
            channels.push(ChannelWindow {
                num_codebooks,
                post_filter: self.post_filter && (1..=POST_FILTER_MAX_Q).contains(&num_codebooks),
                input,
            });
        }
        let flags = channels.iter().map(|c| c.post_filter).collect();
        self.pending.push_back((plan, flags));
        self.post_ms += (self.clock)() - fetched;
        Ok(Some(Window {
            start: first,
            frames,
            channels,
        }))
    }

    /// Takes the network's output for the oldest planned window: per coded
    /// channel, the head's raw output `[frame][2050]` and, exactly for the
    /// channels whose window has the post-filter, its raw gains
    /// `[frame][1025]`. Returns the samples that became final, if any.
    ///
    /// # Errors
    /// Fails when no window is waiting, the lengths or the post-filter
    /// channels do not fit, or the post stage fails.
    pub fn supply(&mut self, head: &[&[f32]], gains: &[Option<&[f32]>]) -> Result<Option<Chunk>> {
        let start = (self.clock)();
        // Everything is checked before the window leaves the queue, so a
        // rejected supply can be retried with the right output.
        let (plan, flags) = self
            .pending
            .front()
            .context("no window is waiting for the network's output")?;
        ensure!(
            head.len() == flags.len() && gains.len() == flags.len(),
            "{} head outputs and {} gain sets for {} coded channels",
            head.len(),
            gains.len(),
            flags.len()
        );
        let frames = plan.window.len();
        let bins = self.synthesis.bins();
        for ((&head, &gains), &filtered) in head.iter().zip(gains).zip(flags) {
            ensure!(
                head.len() == frames * 2 * bins,
                "{} head values for a window of {frames} frames",
                head.len()
            );
            ensure!(
                gains.is_some() == filtered,
                "post-filter gains given for the wrong channels"
            );
            if let Some(gains) = gains {
                ensure!(
                    gains.len() == frames * bins,
                    "{} gain values for a window of {frames} frames",
                    gains.len()
                );
            }
        }
        let (from, to) = (
            (plan.range.start - plan.window.start) * HOP,
            (plan.range.end - plan.window.start) * HOP,
        );
        let mut signals = Vec::with_capacity(flags.len());
        for (&head, &gains) in head.iter().zip(gains) {
            let samples = self
                .synthesis
                .render_head_with(head, gains, &mut self.scratch)?;
            signals.push(samples[from..to].to_vec());
        }
        let (plan, _) = self
            .pending
            .pop_front()
            .context("no window is waiting for the network's output")?;
        let part = self.stream.supply(plan, signals)?;
        let chunk = match part.audio {
            Some((_, audio)) => self.post.push(&audio)?,
            None => None,
        };
        self.post_ms += (self.clock)() - start;
        Ok(chunk)
    }

    /// After [`SplitPlayer::plan`] returned `None` and every window was
    /// supplied: the samples still held back, then `None`.
    ///
    /// # Errors
    /// Fails when windows are still waiting or frames are left to plan.
    pub fn finish(&mut self) -> Result<Option<Chunk>> {
        ensure!(
            self.pending.is_empty() && self.stream.frames_done() == self.stream.frame_count(),
            "the stream is not fully decoded yet"
        );
        if self.post.finished {
            return Ok(None);
        }
        let start = (self.clock)();
        let chunk = self.post.finish()?;
        self.post_ms += (self.clock)() - start;
        Ok(chunk)
    }

    /// The samples of the newest planned window's synthesis that
    /// [`SplitPlayer::supply_signals`] takes: `from..to` of its rendered
    /// samples.
    #[must_use]
    pub fn last_cut(&self) -> Option<(usize, usize)> {
        self.pending.back().map(|(plan, _)| {
            (
                (plan.range.start - plan.window.start) * HOP,
                (plan.range.end - plan.window.start) * HOP,
            )
        })
    }

    /// As [`SplitPlayer::supply`] with the synthesis done elsewhere: per
    /// coded channel, samples `from..to` ([`SplitPlayer::last_cut`] at plan
    /// time) of `Synthesis::render_head_with` of the oldest window.
    ///
    /// # Errors
    /// Fails when no window is waiting, the lengths do not fit, or the post
    /// stage fails.
    pub fn supply_signals(&mut self, signals: Vec<Vec<f32>>) -> Result<Option<Chunk>> {
        let start = (self.clock)();
        let (plan, flags) = self
            .pending
            .front()
            .context("no window is waiting for the network's output")?;
        let want = plan.range.len() * HOP;
        ensure!(
            signals.len() == flags.len() && signals.iter().all(|s| s.len() == want),
            "signals do not fit the oldest window"
        );
        let (plan, _) = self
            .pending
            .pop_front()
            .context("no window is waiting for the network's output")?;
        let part = self.stream.supply(plan, signals)?;
        let chunk = match part.audio {
            Some((_, audio)) => self.post.push(&audio)?,
            None => None,
        };
        self.post_ms += (self.clock)() - start;
        Ok(chunk)
    }

    /// The pages a [`SplitPlayer::plan`] of `max_frames` would range-decode.
    #[must_use]
    pub fn pages_for(&self, max_frames: usize) -> std::ops::Range<usize> {
        self.stream.pages_for(max_frames)
    }

    /// Pages in the file.
    #[must_use]
    pub const fn page_count(&self) -> usize {
        self.stream.page_count()
    }

    /// Takes page `index`'s codes, range-decoded elsewhere, so that no plan
    /// decodes it.
    ///
    /// # Errors
    /// As [`HqStream::supply_page`].
    pub fn supply_page(&mut self, index: usize, codes: &[u16]) -> Result<()> {
        self.stream.supply_page(index, codes)
    }

    /// The oldest planned window not yet supplied: its frames and, per coded
    /// channel, whether it has the post-filter.
    #[must_use]
    pub fn waiting_window(&self) -> Option<(usize, &[bool])> {
        self.pending
            .front()
            .map(|(plan, flags)| (plan.window.len(), flags.as_slice()))
    }

    /// Frames the first plan should cover so that its window yields samples.
    /// Correctness does not depend on it.
    #[must_use]
    pub fn first_frames(&self) -> usize {
        let unit = self.stream.unit_frames();
        let pre_skip = self.stream.info().pre_skip;
        // The decoder's position (pre-skip included) the limiter must reach
        // to return the start sample: the sample itself, plus the limiter's
        // look-ahead past it.
        let target = self.start + pre_skip + 1 + if self.raw { 0 } else { limiter::LOOKAHEAD };
        let need = if self.post.declicker.is_some() {
            // The declicker returns a sample once the next first-quarter
            // window (128 samples each) is decided: its grid gate reads
            // SPAN windows ahead (in the file's first 2 s, as many as come
            // before it), the median MEDIAN more, the repair a gap and its
            // context.
            let win = HOP / 4;
            let window = target.div_ceil(win) + 4;
            let ahead = declick::SPAN.min(window.saturating_sub((pre_skip + 2).div_ceil(win)));
            (window + ahead + declick::MEDIAN + 6) * win + declick::GAP + declick::CONTEXT
        } else {
            target
        };
        // One frame more for the upmix, which runs a frame behind.
        let frames = (need.div_ceil(HOP) + 1).saturating_sub(self.stream.first_frame());
        frames.div_ceil(unit).max(1) * unit
    }

    /// Output sample rate in Hz (44 100).
    #[must_use]
    pub const fn sample_rate(&self) -> usize {
        44_100
    }

    /// Output channel count.
    #[must_use]
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// Coded channel count (one for parametric stereo).
    #[must_use]
    pub const fn coded_channels(&self) -> usize {
        self.stream.info().codebooks.len()
    }

    /// Audio length in samples per channel, after the pre-skip and end trim.
    #[must_use]
    pub const fn audio_length(&self) -> usize {
        self.audio_length
    }

    /// Whether the file is a seamless loop.
    #[must_use]
    pub const fn is_loop(&self) -> bool {
        self.stream.info().looped
    }

    /// The largest codebook count of any coded channel (with the layer, when
    /// one is attached).
    #[must_use]
    pub const fn num_codebooks(&self) -> usize {
        self.num_codebooks
    }

    /// Whether an enhancement layer is attached.
    #[must_use]
    pub const fn is_layered(&self) -> bool {
        self.layered
    }

    /// Milliseconds the cx2 (entropy) decode has taken so far.
    #[must_use]
    pub const fn cx2_ms(&self) -> f64 {
        self.cx2_ms
    }

    /// Milliseconds everything else in the library (the folded input, the
    /// synthesis, stereo, trim, declicker, limiter) has taken.
    #[must_use]
    pub const fn post_ms(&self) -> f64 {
        self.post_ms
    }

    /// Frames the stream decodes.
    #[must_use]
    pub const fn frames_total(&self) -> usize {
        self.stream.frame_count()
    }

    /// Frames supplied so far.
    #[must_use]
    pub const fn frames_done(&self) -> usize {
        self.stream.frames_done()
    }

    /// Frames per unit (page).
    #[must_use]
    pub const fn unit_frames(&self) -> usize {
        self.stream.unit_frames()
    }
}
