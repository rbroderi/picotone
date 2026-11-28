//! The split HQ player ([`SplitPlayer`], whose network runs outside the
//! library) against [`Player`], bit for bit, for every layout, window size and
//! kind of start; and the EnCodec seek plan ([`encodec_seek`]) against the
//! arithmetic it was factored out of. The "outside network" is
//! [`VocosDecoder::head_outputs`] on each window's codes, with the small Vocos
//! fixtures (`tests/data/vocos_tiny`, `vocos_tiny_pf`), so the test needs no
//! weights.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, ensure};
use picotone::ModelKind;
use picotone::cx2::{self, hq::HqModel};
use picotone::dac::HOP;
use picotone::hqstream::{HqDecoder, HqStream};
use picotone::layout::{self, Crossfade};
use picotone::model::EncodedFrame;
use picotone::pico::{self, ChannelLayout, DacInfo, DacStream, Info};
use picotone::player::{
    Chunk, EncodecSeek, ExternalHq, Net, Player, SplitPlayer, Tables, Window, encodec_seek,
    no_clock,
};
use picotone::pstereo;
use picotone::scale;
use picotone::vocos::{self, VocosDecoder};
use picotone::weights::Weights;
use rayon::prelude::*;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

/// A Vocos fixture and the same network as seen from outside.
struct Fixture {
    vocos: &'static VocosDecoder,
    net: &'static ExternalHq,
    codebooks: Vec<f32>,
}

fn fixture(name: &str) -> Result<Fixture> {
    let path = root().join("tests/data").join(name);
    let vocos: &'static VocosDecoder = Box::leak(Box::new(VocosDecoder::load(&path)?));
    let codebooks = Weights::load(&path)?.get("codebooks", &[16, 1024, 8])?;
    let net = ExternalHq::new(codebooks.clone(), vocos.receptive_field())?;
    ensure!(net.codebook_hash() == vocos.codebook_hash());
    Ok(Fixture {
        vocos,
        net: Box::leak(Box::new(net)),
        codebooks,
    })
}

fn table() -> Result<HqModel> {
    HqModel::from_table(&std::fs::read(root().join("models/cx2_dac44.ecxm"))?)
}

fn tables() -> Result<Tables> {
    let mut tables = Tables::new();
    let _: u64 = tables.add(&std::fs::read(root().join("models/cx2_dac44.ecxm"))?)?;
    Ok(tables)
}

fn codes(frames: usize, n: usize, seed: u32) -> Vec<u16> {
    let mut state = seed;
    (0..frames * n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            u16::try_from(state >> 22).unwrap_or(0)
        })
        .collect()
}

fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            #[expect(clippy::cast_precision_loss, reason = "test noise")]
            let v = (state >> 8) as f32 / 16_777_216.0 - 0.5;
            v * 0.5
        })
        .collect()
}

/// The first `keep` of `n` codebooks of each frame.
fn prefix(codes: &[u16], n: usize, keep: usize) -> Vec<u16> {
    codes
        .chunks_exact(n)
        .flat_map(|f| f[..keep].iter().copied())
        .collect()
}

/// A test file, its layer, and which coded channels get the post-filter (for
/// a network that has one).
struct Case {
    name: &'static str,
    bytes: Vec<u8>,
    layer: Option<Vec<u8>>,
    post_filter: Vec<bool>,
}

/// `layered`: the codebooks of a layer over the base `codebooks`.
fn case(
    fx: &Fixture,
    name: &'static str,
    layout: ChannelLayout,
    codebooks: Vec<usize>,
    layered: Option<&[usize]>,
    frames: usize,
    tweak: impl FnOnce(&mut DacInfo),
) -> Result<Case> {
    let table = table()?;
    let mut info = DacInfo {
        codebook_hash: fx.net.codebook_hash(),
        table_hash: table.hash(),
        layout,
        codebooks,
        looped: false,
        pre_skip: 0,
        page_length: pico::DEFAULT_PAGE_FRAMES,
        audio_length: frames * HOP,
        end_trim: 0,
        length_in_header: true,
        output_gain: 0,
        tags: Vec::new(),
    };
    tweak(&mut info);
    let frames = info.frames();
    let books = layered.map_or_else(|| info.codebooks.clone(), <[usize]>::to_vec);
    let combined: Vec<Vec<u16>> = books
        .iter()
        .zip(3..)
        .map(|(&n, seed)| codes(frames, n, seed))
        .collect();
    let channels: Vec<Vec<u16>> = info
        .codebooks
        .iter()
        .zip(&combined)
        .zip(&books)
        .map(|((&b, c), &n)| prefix(c, n, b))
        .collect();
    let parameters = match layout {
        ChannelLayout::Parametric(config) => {
            let n = frames * HOP;
            let (a, b) = (noise(n, 1), noise(n, 2));
            let left: Vec<f32> = a.iter().zip(&b).map(|(x, y)| 0.8 * x + 0.3 * y).collect();
            let right: Vec<f32> = a.iter().zip(&b).map(|(x, y)| 0.4 * x - 0.3 * y).collect();
            let spans = info.pages();
            let params = pstereo::analyse(&left, &right, &spans, config);
            pstereo::write_pages(&params, &spans, config)
        }
        _ => Vec::new(),
    };
    let bytes = pico::write_dac_parametric(&info, &table, &channels, &parameters)?;
    let layer = match layered {
        Some(books) => Some(pico::write_dac_layer(
            &DacStream::parse(&bytes)?,
            layout,
            books.to_vec(),
            &table,
            &combined,
            1,
        )?),
        None => None,
    };
    let has_pf = fx.vocos.has_post_filter();
    Ok(Case {
        name,
        bytes,
        layer,
        post_filter: books
            .iter()
            .map(|&n| has_pf && (1..=5).contains(&n))
            .collect(),
    })
}

#[expect(clippy::too_many_lines, reason = "one entry per layout")]
fn cases(fx: &Fixture) -> Result<Vec<Case>> {
    let mut list = vec![
        case(
            fx,
            "mono q9",
            ChannelLayout::Mono,
            vec![9],
            None,
            260,
            |i| {
                i.pre_skip = 300;
                i.end_trim = 1000;
                i.audio_length -= 77;
            },
        )?,
        case(
            fx,
            "lr q5/q1",
            ChannelLayout::LeftRight,
            vec![5, 1],
            None,
            250,
            |i| {
                i.pre_skip = 700;
            },
        )?,
        case(
            fx,
            "ms 9+4",
            ChannelLayout::MidSide,
            vec![9, 4],
            None,
            240,
            |i| {
                i.pre_skip = 512 * 3 + 5;
            },
        )?,
        case(
            fx,
            "ms 5+2",
            ChannelLayout::MidSide,
            vec![5, 2],
            None,
            240,
            |i| {
                i.end_trim = 3000;
            },
        )?,
        case(
            fx,
            "parametric q3",
            ChannelLayout::Parametric(pstereo::Config::DEFAULT),
            vec![3],
            None,
            250,
            |i| i.end_trim = 2000,
        )?,
        case(
            fx,
            "mono loop q4",
            ChannelLayout::Mono,
            vec![4],
            None,
            230,
            |i| {
                i.looped = true;
                i.pre_skip = 4000;
                i.end_trim = 1500;
            },
        )?,
        case(
            fx,
            "lr q3+16 layered",
            ChannelLayout::LeftRight,
            vec![3, 3],
            Some(&[16, 16]),
            230,
            |_| {},
        )?,
        case(
            fx,
            "mono q3, shorter than one context",
            ChannelLayout::Mono,
            vec![3],
            None,
            20,
            |i| {
                i.pre_skip = 900;
                i.end_trim = 400;
            },
        )?,
        case(
            fx,
            "mono q2, 30-frame pages, no length in the header, long",
            ChannelLayout::Mono,
            vec![2],
            None,
            700,
            |i| {
                i.page_length = 30;
                i.length_in_header = false;
                i.end_trim = 600;
            },
        )?,
    ];
    // Parametric stereo above the declicker's tiers, on short pages: the
    // upmix runs a frame behind and nothing else holds samples back.
    for (name, books, pages) in [
        ("parametric q6, 1-frame pages", 6, 1),
        ("parametric q6, 2-frame pages", 6, 2),
        ("parametric q6, 3-frame pages", 6, 3),
        ("parametric q6, 6-frame pages", 6, 6),
        ("parametric q9, 2-frame pages", 9, 2),
    ] {
        list.push(case(
            fx,
            name,
            ChannelLayout::Parametric(pstereo::Config::DEFAULT),
            vec![books],
            None,
            60,
            |i| i.page_length = pages,
        )?);
    }
    Ok(list)
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Every coded channel's codes (with the layer).
fn all_codes(case: &Case) -> Result<Vec<Vec<u16>>> {
    let mut stream = DacStream::parse(&case.bytes)?;
    if let Some(layer) = &case.layer {
        stream.attach_layer(layer)?;
    }
    stream.decode_all(&table()?)
}

/// Per coded channel, the head's raw output and the post-filter's raw gains.
type Outputs = (Vec<Vec<f32>>, Vec<Option<Vec<f32>>>);

/// The outside network on a window: checks its input against the codes, then
/// gives the head's raw output and the post-filter's raw gains.
fn network(fx: &Fixture, case: &Case, codes: &[Vec<u16>], window: &Window) -> Result<Outputs> {
    ensure!(
        window.channels.len() == codes.len(),
        "{}: channels",
        case.name
    );
    let (mut heads, mut gains) = (Vec::new(), Vec::new());
    for ((channel, all), &filtered) in window.channels.iter().zip(codes).zip(&case.post_filter) {
        let n = channel.num_codebooks;
        let codes = &all[window.start * n..(window.start + window.frames) * n];
        ensure!(
            channel.post_filter == filtered,
            "{}: post-filter flag",
            case.name
        );
        ensure!(
            channel.input.len() == window.frames * 144,
            "{}: input",
            case.name
        );
        for (row, frame) in channel
            .input
            .as_chunks::<144>()
            .0
            .iter()
            .zip(codes.chunks_exact(n))
        {
            for (i, cell) in row.as_chunks::<9>().0.iter().enumerate() {
                if i < n {
                    let entry = (i * 1024 + usize::from(frame[i])) * 8;
                    ensure!(
                        same_bits(&cell[..8], &fx.codebooks[entry..entry + 8])
                            && cell[8].to_bits() == 1.0_f32.to_bits(),
                        "{}: folded input",
                        case.name
                    );
                } else {
                    ensure!(
                        cell.iter().all(|v| v.to_bits() == 0),
                        "{}: padding",
                        case.name
                    );
                }
            }
        }
        let (head, g) = fx.vocos.head_outputs(codes, n)?;
        ensure!(g.is_some() == filtered, "{}: gains", case.name);
        heads.push(head);
        gains.push(g);
    }
    Ok((heads, gains))
}

/// Adds a chunk to `out`, checking that chunks are contiguous.
fn take(chunk: &Chunk, next: &mut usize, out: &mut Vec<f32>) {
    assert_eq!(chunk.offset, *next, "chunks must be contiguous");
    assert!(!chunk.audio.is_empty());
    *next += chunk.audio.len();
    out.extend_from_slice(chunk.audio.data());
}

/// The split player's whole output from `start`, `depth` windows planned
/// ahead, `raw` without the declicker and limiter.
fn split(
    fx: &Fixture,
    case: &Case,
    codes: &[Vec<u16>],
    tables: &Tables,
    (start, max_frames, depth, raw): (usize, usize, usize, bool),
) -> Result<Vec<f32>> {
    let mut p = SplitPlayer::open(
        fx.net,
        fx.vocos.has_post_filter(),
        &case.bytes,
        case.layer.as_deref(),
        tables,
        start,
        raw,
        no_clock,
    )?;
    let (mut out, mut next) = (Vec::new(), start);
    let mut queue = VecDeque::new();
    loop {
        while queue.len() < depth {
            match p.plan(max_frames)? {
                Some(window) => queue.push_back(window),
                None => break,
            }
        }
        let Some(window) = queue.pop_front() else {
            break;
        };
        let (heads, gains) = network(fx, case, codes, &window)?;
        let heads: Vec<&[f32]> = heads.iter().map(Vec::as_slice).collect();
        let gains: Vec<Option<&[f32]>> = gains.iter().map(Option::as_deref).collect();
        if let Some(chunk) = p.supply(&heads, &gains)? {
            take(&chunk, &mut next, &mut out);
        }
    }
    while let Some(chunk) = p.finish()? {
        take(&chunk, &mut next, &mut out);
    }
    ensure!(
        p.frames_done() == p.frames_total(),
        "{}: frames left",
        case.name
    );
    ensure!(next == p.audio_length(), "{}: ended at {next}", case.name);
    Ok(out)
}

fn reference(fx: &Fixture, case: &Case, tables: &Tables, start: usize) -> Result<Vec<f32>> {
    let net = Net::Hq(fx.vocos);
    let mut p = Player::open(
        net,
        &case.bytes,
        case.layer.as_deref(),
        tables,
        start,
        no_clock,
    )?;
    let mut out = Vec::new();
    while let Some(chunk) = p.decode_units(usize::MAX)? {
        out.extend_from_slice(chunk.audio.data());
    }
    Ok(out)
}

fn starts(total: usize) -> Vec<usize> {
    [
        0,
        1,
        2340,
        2425,
        2426,
        22_050,
        44_100,
        83_790,
        92_610,
        97_465,
        97_466,
        total * 37 / 100,
        total * 81 / 100,
        total - 1,
    ]
    .into_iter()
    .filter(|&s| s < total)
    .collect()
}

fn split_equals_player(name: &str) -> Result<()> {
    let fx = fixture(name)?;
    let tables = tables()?;
    for case in cases(&fx)? {
        let codes = all_codes(&case)?;
        let channels = DacStream::parse(&case.bytes)?.info.layout.output_channels();
        let total = reference(&fx, &case, &tables, 0)?.len() / channels;
        starts(total).par_iter().try_for_each(|&start| -> Result<()> {
            let want = reference(&fx, &case, &tables, start)?;
            let runs = [(1, 2), (30, 2), (80, 2), (137, 2), (640, 2), (80, 1)];
            for (max_frames, depth) in runs {
                let got = split(&fx, &case, &codes, &tables, (start, max_frames, depth, false))?;
                ensure!(
                    same_bits(&got, &want),
                    "{} ({name}): start {start}, {max_frames} frames, depth {depth}: {} of {} values",
                    case.name,
                    got.len(),
                    want.len()
                );
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn split_player_equals_player_bit_for_bit() -> Result<()> {
    split_equals_player("vocos_tiny.safetensors")
}

#[test]
fn split_player_with_post_filter_equals_player_bit_for_bit() -> Result<()> {
    split_equals_player("vocos_tiny_pf.safetensors")
}

/// A raw decode is the stream's trimmed output, without the declicker or
/// the limiter, from the start sample itself.
#[test]
fn raw_split_decode_is_the_trimmed_stream() -> Result<()> {
    let fx = fixture("vocos_tiny_pf.safetensors")?;
    let tables = tables()?;
    let table = table()?;
    let decoder: &dyn HqDecoder = fx.vocos;
    for case in cases(&fx)? {
        let codes = all_codes(&case)?;
        let open = || -> Result<DacStream> {
            let mut stream = DacStream::parse(&case.bytes)?;
            if let Some(layer) = &case.layer {
                stream.attach_layer(layer)?;
            }
            Ok(stream)
        };
        let total = open()?.info.playable_samples();
        for start in [0, 2426, total / 2] {
            let want = HqStream::new(open()?, &table, decoder, start)?.decode_rest()?;
            let got = split(&fx, &case, &codes, &tables, (start, 80, 2, true))?;
            ensure!(
                same_bits(&got, want.data()),
                "{}: raw from {start}",
                case.name
            );
        }
    }
    Ok(())
}

/// How [`helper_split`] shares the work out, as the browser's helper workers
/// do: pages range-decoded elsewhere ([`SplitPlayer::supply_page`]) and the
/// synthesis done elsewhere ([`SplitPlayer::supply_signals`]).
#[derive(Clone, Copy, Debug)]
enum Helpers {
    /// Every page elsewhere, supplied last to first; the synthesis elsewhere.
    Both,
    /// Every other page elsewhere; the synthesis in the player.
    SomePages,
    /// No page elsewhere; the synthesis elsewhere.
    Render,
}

/// As [`split`], the pages and the synthesis shared out as `helpers` says.
/// With the synthesis elsewhere, three windows are planned ahead (two on the
/// GPU, one rendering), as in the browser.
fn helper_split(
    fx: &Fixture,
    case: &Case,
    codes: &[Vec<u16>],
    tables: &Tables,
    (start, max_frames, helpers): (usize, usize, Helpers),
) -> Result<Vec<f32>> {
    let mut pages = DacStream::parse(&case.bytes)?;
    if let Some(layer) = &case.layer {
        pages.attach_layer(layer)?;
    }
    let table = table()?;
    let synthesis = vocos::Synthesis::new(4 * HOP)?;
    let mut scratch = vocos::RenderScratch::new();
    let mut p = open_split(fx, case, tables, start, false)?;
    let (mut out, mut next) = (Vec::new(), start);
    let mut queue = VecDeque::new();
    let mut first = true;
    let depth = if matches!(helpers, Helpers::SomePages) { 2 } else { 3 };
    loop {
        while queue.len() < depth {
            let want = if first { p.first_frames() } else { max_frames };
            first = false;
            let range = p.pages_for(want);
            ensure!(range.end <= p.page_count(), "{}: pages", case.name);
            let picked: Vec<usize> = match helpers {
                Helpers::Both => range.rev().collect(),
                Helpers::SomePages => range.filter(|i| i % 2 == 0).collect(),
                Helpers::Render => Vec::new(),
            };
            for index in picked {
                let page = pages.decode_page(&table, index)?.concat();
                ensure!(
                    p.supply_page(index, &page[1..]).is_err(),
                    "{}: short page",
                    case.name
                );
                p.supply_page(index, &page)?;
            }
            match p.plan(want)? {
                Some(window) => {
                    let cut = p.last_cut().context("no cut")?;
                    queue.push_back((window, cut));
                }
                None => break,
            }
        }
        let Some((window, (from, to))) = queue.pop_front() else {
            break;
        };
        let (heads, gains) = network(fx, case, codes, &window)?;
        let chunk = if matches!(helpers, Helpers::SomePages) {
            let heads: Vec<&[f32]> = heads.iter().map(Vec::as_slice).collect();
            let gains: Vec<Option<&[f32]>> = gains.iter().map(Option::as_deref).collect();
            p.supply(&heads, &gains)?
        } else {
            let mut signals = Vec::new();
            for (head, gains) in heads.iter().zip(&gains) {
                let samples = synthesis.render_head_with(head, gains.as_deref(), &mut scratch)?;
                signals.push(samples[from..to].to_vec());
            }
            let mut short = signals.clone();
            ensure!(short[0].pop().is_some(), "{}: an empty window", case.name);
            ensure!(
                p.supply_signals(short).is_err(),
                "{}: short signals",
                case.name
            );
            p.supply_signals(signals)?
        };
        if let Some(chunk) = chunk {
            take(&chunk, &mut next, &mut out);
        }
    }
    ensure!(
        p.supply_page(0, &[]).is_err(),
        "{}: a used page was taken",
        case.name
    );
    while let Some(chunk) = p.finish()? {
        take(&chunk, &mut next, &mut out);
    }
    ensure!(next == p.audio_length(), "{}: ended at {next}", case.name);
    Ok(out)
}

/// Pages range-decoded and windows rendered outside the player (as the
/// browser's helper workers do) give the player's output bit for bit, for
/// every layout, loop and layer, whole and from seeks.
#[test]
fn helper_pages_and_renders_equal_the_player() -> Result<()> {
    let tables = tables()?;
    for name in ["vocos_tiny.safetensors", "vocos_tiny_pf.safetensors"] {
        let fx = fixture(name)?;
        for case in cases(&fx)? {
            let codes = all_codes(&case)?;
            let channels = DacStream::parse(&case.bytes)?.info.layout.output_channels();
            let total = reference(&fx, &case, &tables, 0)?.len() / channels;
            let starts: Vec<usize> = [0, 2426, total * 37 / 100, total - 1]
                .into_iter()
                .filter(|&s| s < total)
                .collect();
            starts.par_iter().try_for_each(|&start| -> Result<()> {
                let want = reference(&fx, &case, &tables, start)?;
                for helpers in [Helpers::Both, Helpers::SomePages, Helpers::Render] {
                    for max_frames in [80, 37] {
                        let got =
                            helper_split(&fx, &case, &codes, &tables, (start, max_frames, helpers))?;
                        ensure!(
                            same_bits(&got, &want),
                            "{} ({name}): start {start}, {max_frames} frames, {helpers:?}: {} of {} values",
                            case.name,
                            got.len(),
                            want.len()
                        );
                    }
                }
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// Opens a split player on `case` from `start`.
fn open_split(
    fx: &Fixture,
    case: &Case,
    tables: &Tables,
    start: usize,
    raw: bool,
) -> Result<SplitPlayer> {
    SplitPlayer::open(
        fx.net,
        fx.vocos.has_post_filter(),
        &case.bytes,
        case.layer.as_deref(),
        tables,
        start,
        raw,
        no_clock,
    )
}

/// Whether a first window of `first_frames()` frames from `start` yields a
/// chunk at `start`; `None` when that window already reaches the end (where
/// the post stage holds the last samples until the finish).
fn first_window_yields(
    fx: &Fixture,
    case: &Case,
    codes: &[Vec<u16>],
    tables: &Tables,
    (start, raw): (usize, bool),
) -> Result<Option<bool>> {
    let mut p = open_split(fx, case, tables, start, raw)?;
    if start == 0 && !raw {
        // One page, or a few frames when pages are that short.
        ensure!(
            p.first_frames() <= p.unit_frames().max(4),
            "{}: one page",
            case.name
        );
    }
    let window = p.plan(p.first_frames())?.context("no first window")?;
    let (heads, gains) = network(fx, case, codes, &window)?;
    let heads: Vec<&[f32]> = heads.iter().map(Vec::as_slice).collect();
    let gains: Vec<Option<&[f32]>> = gains.iter().map(Option::as_deref).collect();
    let chunk = p.supply(&heads, &gains)?;
    if p.frames_done() == p.frames_total() {
        return Ok(None);
    }
    Ok(Some(chunk.is_some_and(|c| c.offset == start)))
}

/// A first window of `first_frames()` frames yields a chunk at the start
/// sample, with and without the declicker and the limiter.
#[test]
fn a_first_window_of_first_frames_yields_audio() -> Result<()> {
    let tables = tables()?;
    let mut checked = 0;
    for name in ["vocos_tiny.safetensors", "vocos_tiny_pf.safetensors"] {
        let fx = fixture(name)?;
        for case in cases(&fx)? {
            let codes = all_codes(&case)?;
            let total = reference(&fx, &case, &tables, 0)?.len()
                / DacStream::parse(&case.bytes)?.info.layout.output_channels();
            let mut list = starts(total);
            list.extend(
                [total / 2 + 97_465, total - 30_000]
                    .into_iter()
                    .filter(|&s| s < total),
            );
            for start in list {
                for raw in [false, true] {
                    match first_window_yields(&fx, &case, &codes, &tables, (start, raw))? {
                        Some(true) => checked += 1,
                        Some(false) => anyhow::bail!(
                            "{} ({name}): start {start}, raw {raw}: no audio from the first window",
                            case.name
                        ),
                        None => {}
                    }
                }
            }
        }
    }
    ensure!(checked > 200, "only {checked} first windows were checked");
    Ok(())
}

/// A supply that is rejected (wrong lengths, gains for the wrong channels,
/// too few channels) changes nothing: the right output for the same window
/// is then taken, and the decode equals the player's.
#[test]
fn a_rejected_supply_can_be_retried() -> Result<()> {
    let fx = fixture("vocos_tiny_pf.safetensors")?;
    let tables = tables()?;
    for case in cases(&fx)? {
        let codes = all_codes(&case)?;
        let start = 2426;
        let want = reference(&fx, &case, &tables, start)?;
        let mut p = open_split(&fx, &case, &tables, start, false)?;
        let (mut out, mut next) = (Vec::new(), start);
        let mut queue = VecDeque::new();
        loop {
            while queue.len() < 2 {
                match p.plan(80)? {
                    Some(window) => queue.push_back(window),
                    None => break,
                }
            }
            let Some(window) = queue.pop_front() else {
                break;
            };
            let (heads, gains) = network(&fx, &case, &codes, &window)?;
            let heads: Vec<&[f32]> = heads.iter().map(Vec::as_slice).collect();
            let gains: Vec<Option<&[f32]>> = gains.iter().map(Option::as_deref).collect();
            // A head one frame short.
            let short: Vec<&[f32]> = heads.iter().map(|h| &h[..h.len() - 2050]).collect();
            ensure!(
                p.supply(&short, &gains).is_err(),
                "{}: short head",
                case.name
            );
            // Gains for the wrong channels.
            let flipped: Vec<Option<&[f32]>> = gains
                .iter()
                .map(|g| match g {
                    Some(_) => None,
                    None => Some(&heads[0][..window.frames * 1025]),
                })
                .collect();
            ensure!(
                p.supply(&heads, &flipped).is_err(),
                "{}: wrong gains",
                case.name
            );
            // Gains of the wrong length.
            if gains.iter().any(Option::is_some) {
                let cut: Vec<Option<&[f32]>> =
                    gains.iter().map(|g| g.map(|g| &g[..g.len() - 1])).collect();
                ensure!(
                    p.supply(&heads, &cut).is_err(),
                    "{}: short gains",
                    case.name
                );
            }
            // Too few channels.
            ensure!(
                p.supply(&heads[1..], &gains[1..]).is_err(),
                "{}: channels",
                case.name
            );
            if let Some(chunk) = p.supply(&heads, &gains)? {
                take(&chunk, &mut next, &mut out);
            }
        }
        while let Some(chunk) = p.finish()? {
            take(&chunk, &mut next, &mut out);
        }
        ensure!(same_bits(&out, &want), "{}: retried decode", case.name);
    }
    Ok(())
}

/// The seek arithmetic as `EncodecStream::new` had it inline.
fn old_seek(stream: &pico::Stream, start_sample: usize) -> Result<EncodecSeek> {
    let info = &stream.info;
    let playable = info.playable_samples();
    let first_segment = match (info.stride, info.looped) {
        (Some(stride), false) if start_sample > 0 => {
            let layout = info.layout()?;
            let length = layout.segment_length().context("segment length")?;
            let count = layout.segment_count(info.audio_length);
            let mut first = 0;
            for j in 1..count {
                if (j - 1) * stride + length <= start_sample + info.pre_skip {
                    first = j;
                } else {
                    break;
                }
            }
            first
        }
        _ => 0,
    };
    let raw_start = first_segment * info.stride.unwrap_or(0);
    let (trim_pre_skip, trim_length, trim_looped, drop) = if first_segment == 0 {
        (info.pre_skip, playable, info.looped, start_sample)
    } else {
        (
            start_sample + info.pre_skip - raw_start,
            playable - start_sample,
            false,
            0,
        )
    };
    let first_page = stream
        .spans
        .iter()
        .position(|span| span.segments.contains(&first_segment))
        .context("no page holds the start segment")?;
    let skip = first_segment - stream.spans[first_page].segments.start;
    Ok(EncodecSeek {
        first_segment,
        first_page,
        skip,
        raw_start,
        trim_pre_skip,
        trim_length,
        trim_looped,
        drop,
    })
}

/// `encodec_seek` equals the old arithmetic on the layouts of the wasm
/// bindings' stream tests, at every start on a grid and the edge cases.
#[test]
#[expect(clippy::too_many_lines, reason = "the files, then the starts")]
fn encodec_seek_equals_the_inline_arithmetic() -> Result<()> {
    // (model, seconds, stride, cross-fade, loop, page length)
    let cases = [
        (
            ModelKind::Stereo48k,
            3.5,
            Some(47_520),
            Crossfade::Triangle,
            false,
            1,
        ),
        (
            ModelKind::Stereo48k,
            5.2,
            Some(47_520),
            Crossfade::Triangle,
            false,
            2,
        ),
        (
            ModelKind::Mono24k,
            3.5,
            None,
            Crossfade::Triangle,
            false,
            75,
        ),
        (
            ModelKind::Stereo48k,
            3.2,
            Some(44_800),
            Crossfade::EdgeAvoiding,
            true,
            1,
        ),
        (
            ModelKind::Stereo48k,
            4.4,
            Some(44_800),
            Crossfade::EdgeAvoiding,
            false,
            2,
        ),
        (ModelKind::Mono24k, 2.5, None, Crossfade::Triangle, true, 75),
    ];
    let t48 = cx2::Model::from_table(&std::fs::read(
        root().join("models/cx2_encodec_48khz_net2_v5.ecxm"),
    )?)?;
    let t24 = cx2::Model::from_table(&std::fs::read(
        root().join("models/cx2_encodec_24khz_v5.ecxm"),
    )?)?;
    let mut compared = 0;
    for (kind, seconds, stride, crossfade, looped, page_length) in cases {
        let (rate, table, num_codebooks) = match kind {
            ModelKind::Stereo48k => (48_000, &t48, 4),
            ModelKind::Mono24k => (24_000, &t24, 8),
        };
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "test lengths"
        )]
        let len = (seconds * f64::from(u32::try_from(rate)?)) as usize;
        let mut info = Info {
            model: kind,
            table_hash: table.hash(),
            num_codebooks,
            stride,
            crossfade,
            looped,
            pre_skip: 0,
            page_length,
            audio_length: len,
            end_trim: 0,
            length_in_header: true,
            output_gain: 0,
            tags: Vec::new(),
        };
        if looped {
            let (pre, post) = layout::loop_padding(rate);
            info.pre_skip = pre;
            info.end_trim = post;
            info.audio_length = len + pre + post;
        }
        let layout = info.layout()?;
        let frames: Vec<EncodedFrame> = layout
            .segment_frames(info.audio_length)
            .into_iter()
            .map(|count| EncodedFrame {
                scale: layout.normalizes().then(|| scale::dequantize(1000)),
                num_codebooks,
                codes: codes(count, num_codebooks, 9),
            })
            .collect();
        let stream = pico::Stream::parse(&pico::write(table, &info, &frames)?)?;
        let playable = stream.info.playable_samples();
        let mut starts = vec![0, 1, playable / 3, playable / 2 + 7, playable - 1];
        starts.extend((0..playable).step_by(997));
        if let Some(stride) = stride {
            for j in 1..=playable / stride {
                let edge = (j - 1) * stride + 48_000;
                for s in [edge.saturating_sub(1), edge, edge + 1] {
                    starts.push(s.saturating_sub(info.pre_skip));
                }
            }
        }
        for start in starts.into_iter().filter(|&s| s < playable) {
            assert_eq!(
                encodec_seek(&stream, start)?,
                old_seek(&stream, start)?,
                "{kind:?} {seconds} s: start {start}"
            );
            compared += 1;
        }
        assert!(encodec_seek(&stream, playable).is_err());
    }
    assert!(compared > 500);
    Ok(())
}
