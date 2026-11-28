//! The Vocos HQ decoder against PyTorch (random-init fixtures written by
//! `tools/vocos_fixture.py`), and its chunked and streaming decodes against
//! a whole-file decode, bit for bit, with and without the low-tier
//! post-filter (`tools/postfilter_fixture.py`).

use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, ensure};
use picotone::cx2::hq::HqModel;
use picotone::dac::{CODEBOOKS, HOP};
use picotone::hqstream::{HqDecoder, HqStream};
use picotone::pico::{self, ChannelLayout, DacInfo, DacStream};
use picotone::vocos::{POST_FILTER_MAX_Q, Synthesis, VocosDecoder};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// A `[frames, 16]` little-endian u16 `.npy` file (format 1.0).
fn read_codes(path: &Path) -> Result<(Vec<u16>, usize)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        bytes.len() > 10 && &bytes[1..6] == b"NUMPY",
        "not a .npy file"
    );
    let header_len = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let header = std::str::from_utf8(&bytes[10..10 + header_len])?;
    ensure!(
        header.contains("<u2") && header.contains("False"),
        "unexpected header {header}"
    );
    let codes: Vec<u16> = bytes[10 + header_len..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| u16::from_le_bytes(b))
        .collect();
    ensure!(
        codes.len().is_multiple_of(CODEBOOKS),
        "codes are not [frames, {CODEBOOKS}]"
    );
    let frames = codes.len() / CODEBOOKS;
    Ok((codes, frames))
}

fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect())
}

/// The first `n` codebooks of `[frames, 16]` codes.
fn tier(codes: &[u16], n: usize) -> Vec<u16> {
    codes
        .as_chunks::<CODEBOOKS>()
        .0
        .iter()
        .flat_map(|f| f[..n].iter().copied())
        .collect()
}

/// Max abs error, its ratio to the reference peak, and the SNR in dB.
fn compare(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
    let mut err = 0.0_f64;
    let mut noise = 0.0_f64;
    let mut signal = 0.0_f64;
    let mut peak = 0.0_f64;
    for (&g, &w) in got.iter().zip(want) {
        let d = f64::from(g) - f64::from(w);
        err = err.max(d.abs());
        noise += d * d;
        signal += f64::from(w) * f64::from(w);
        peak = peak.max(f64::from(w).abs());
    }
    (err, err / peak, 10.0 * (signal / noise.max(1e-300)).log10())
}

/// Checks `<stem>.q<n>.f32` for each tier present against a Rust decode.
fn parity(stem: &Path, tiers: &[usize]) -> Result<()> {
    let d = VocosDecoder::load(&stem.with_extension("safetensors"))?;
    let name = stem
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let (codes, frames) = read_codes(&stem.with_file_name(format!("{name}.codes.npy")))?;
    for &n in tiers {
        let want = read_f32(&stem.with_file_name(format!("{name}.q{n}.f32")))?;
        let got = d.decode(&tier(&codes, n), n)?;
        assert_eq!(got.len(), frames * HOP);
        assert_eq!(want.len(), got.len());
        let (err, rel, snr) = compare(&got, &want);
        eprintln!("{name} q{n}: max abs error {err:.3e} ({rel:.3e} of peak), SNR {snr:.1} dB");
        assert!(
            rel < 1e-4,
            "{name} q{n}: max error {err:e} is {rel:e} of peak"
        );
    }
    Ok(())
}

#[test]
fn matches_pytorch_on_the_tiny_fixture() -> Result<()> {
    parity(&root().join("tests/data/vocos_tiny"), &[16, 9, 4, 1])
}

/// The full-size (512 wide, 8 blocks) random-init model, when it has been
/// generated into `work/vocos/full` (see `tools/vocos_fixture.py`).
#[test]
fn matches_pytorch_at_full_size() -> Result<()> {
    let stem = root().join("work/vocos/full");
    if !stem.with_extension("safetensors").exists() {
        eprintln!("skipped: work/vocos/full.safetensors is not there");
        return Ok(());
    }
    parity(&stem, &[16, 9, 5, 1])?;
    let d = VocosDecoder::load(&stem.with_extension("safetensors"))?;
    let c = codes(200, 9, 5);
    let whole = d.decode_chunked(&c, 9, usize::MAX)?;
    for chunk in [1, 13, 64, 100] {
        assert!(
            same_bits(&whole, &d.decode_chunked(&c, 9, chunk)?),
            "chunk {chunk}"
        );
    }
    Ok(())
}

fn tiny() -> Result<VocosDecoder> {
    VocosDecoder::load(&root().join("tests/data/vocos_tiny.safetensors"))
}

/// The tiny decoder with a random post-filter (`tools/postfilter_fixture.py`).
fn tiny_pf() -> Result<VocosDecoder> {
    VocosDecoder::load(&root().join("tests/data/vocos_tiny_pf.safetensors"))
}

/// Both fixtures, with their receptive fields.
fn fixtures() -> Result<[(VocosDecoder, usize); 2]> {
    Ok([(tiny()?, 29), (tiny_pf()?, 41)])
}

/// Pseudo-random codes.
fn codes(frames: usize, n: usize, seed: u32) -> Vec<u16> {
    let mut state = seed;
    (0..frames * n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            u16::try_from(state >> 22).unwrap_or(0)
        })
        .collect()
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn chunked_decodes_equal_the_whole_file_bit_for_bit() -> Result<()> {
    for (d, field) in fixtures()? {
        assert_eq!(d.receptive_field(), field);
        for (frames, n) in [(300, 9), (300, 5), (131, 3), (5, 2), (1, 9), (1, 1)] {
            let c = codes(frames, n, 11);
            let whole = d.decode_chunked(&c, n, 100_000)?;
            assert_eq!(whole.len(), frames * HOP);
            assert!(whole.iter().all(|v| v.is_finite()));
            for chunk in [1, 7, 40, 80, 256] {
                let parts = d.decode_chunked(&c, n, chunk)?;
                assert!(
                    same_bits(&whole, &parts),
                    "field {field}: {frames} frames q{n}, chunk {chunk}"
                );
            }
        }
    }
    Ok(())
}

/// The shipped decoder and post-filter against the training code's output,
/// when `PICOTONE_PF_REF` names a folder of reference cases: per case
/// `n_q`, and per channel `codes.chC.u16` (`[frames][n_q]`), `frozen.chC.f32`
/// (the decoder without the post-filter) and `pf.chC.f32` (with it).
#[test]
fn shipped_post_filter_matches_the_training_code() -> Result<()> {
    let Some(dir) = std::env::var_os("PICOTONE_PF_REF") else {
        eprintln!("skipped: PICOTONE_PF_REF is not set");
        return Ok(());
    };
    let d = VocosDecoder::load(&root().join("weights/dac44_vocos.safetensors"))?;
    ensure!(d.has_post_filter(), "weights/dac44_vocos has no post-filter");
    let mut cases: Vec<_> = std::fs::read_dir(&dir)?.collect::<Result<_, _>>()?;
    cases.sort_by_key(std::fs::DirEntry::path);
    ensure!(!cases.is_empty(), "no reference cases");
    for case in cases {
        let case = case.path();
        let n: usize = std::fs::read_to_string(case.join("n_q"))?.trim().parse()?;
        for ch in 0..2 {
            let codes: Vec<u16> = std::fs::read(case.join(format!("codes.ch{ch}.u16")))?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_le_bytes(b))
                .collect();
            let got = d.decode(&codes, n)?;
            let pf = read_f32(&case.join(format!("pf.ch{ch}.f32")))?;
            let frozen = read_f32(&case.join(format!("frozen.ch{ch}.f32")))?;
            assert_eq!(got.len(), pf.len());
            let (err, rel, snr) = compare(&got, &pf);
            let (moved, _, _) = compare(&frozen, &pf);
            eprintln!(
                "{} ch{ch}: max abs error {err:.3e} ({rel:.3e} of peak), SNR {snr:.1} dB; \
                 the post-filter itself moves samples by up to {moved:.3e}",
                case.display()
            );
            assert!(rel < 1e-4, "{}: max error {err:e}", case.display());
        }
    }
    Ok(())
}

/// The post-filter changes tiers 1 to 5 and leaves the others bit for bit.
#[test]
fn the_post_filter_runs_at_tiers_1_to_5_only() -> Result<()> {
    let (plain, pf) = (tiny()?, tiny_pf()?);
    assert!(!plain.has_post_filter() && pf.has_post_filter());
    for n in [1, 3, 5, 6, 9, 16] {
        let c = codes(120, n, 5);
        let (a, b) = (plain.decode(&c, n)?, pf.decode(&c, n)?);
        if n <= POST_FILTER_MAX_Q {
            let moved = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            assert!(moved > a.len() / 2, "q{n}: only {moved} of {} samples changed", a.len());
            assert!(b.iter().all(|v| v.is_finite()), "q{n}");
        } else {
            assert!(same_bits(&a, &b), "q{n}");
        }
    }
    Ok(())
}

/// The head's raw output and the post-filter's gains, rendered by
/// `Synthesis::render_head`, equal `decode` bit for bit (the split a network
/// run elsewhere uses).
#[test]
fn head_outputs_rendered_equal_the_decode_bit_for_bit() -> Result<()> {
    let (all, frames) = read_codes(&root().join("tests/data/vocos_tiny.codes.npy"))?;
    let synthesis = Synthesis::new(2048)?;
    for (d, _) in fixtures()? {
        for n in [1, 3, 5, 6, 9, 16] {
            for range in [0..frames, 7..frames - 3, 0..1] {
                let c = tier(&all[range.start * CODEBOOKS..range.end * CODEBOOKS], n);
                let (head, gains) = d.head_outputs(&c, n)?;
                let runs = d.has_post_filter() && n <= POST_FILTER_MAX_Q;
                assert_eq!(gains.is_some(), runs, "q{n}");
                assert_eq!(head.len(), range.len() * (2048 + 2));
                let got = synthesis.render_head(&head, gains.as_deref())?;
                assert!(same_bits(&got, &d.decode(&c, n)?), "q{n} {range:?}");
            }
        }
    }
    assert_eq!(tiny()?.post_filter_blocks(), 0);
    assert!(tiny_pf()?.post_filter_blocks() > 0);
    Ok(())
}

/// The dump of `picotone dev hq-head` (head, then gains), rendered, equals the
/// decode of the same cut of codes bit for bit; a wrong slice or a swapped
/// head and gains would not.
#[test]
fn the_hq_head_dump_renders_to_the_decode() -> Result<()> {
    let (all, _) = read_codes(&root().join("tests/data/vocos_tiny.codes.npy"))?;
    let d = tiny_pf()?;
    let synthesis = Synthesis::new(2048)?;
    let (width, bins) = (2 * d.bins(), d.bins());
    for (n, start, frames) in [(3, 5, 20), (5, 0, 7), (9, 11, 30)] {
        let out = std::env::temp_dir().join(format!("picotone_hq_head_{}_{n}.f32", std::process::id()));
        let status = std::process::Command::new(env!("CARGO_BIN_EXE_picotone"))
            .args(["dev", "hq-head", "--decoder"])
            .arg(root().join("tests/data/vocos_tiny_pf.safetensors"))
            .arg("--codes")
            .arg(root().join("tests/data/vocos_tiny.codes.npy"))
            .args(["--codebooks", &n.to_string(), "--start", &start.to_string()])
            .args(["--frames", &frames.to_string()])
            .arg(&out)
            .status()?;
        ensure!(status.success(), "dev hq-head failed");
        let dump = read_f32(&out)?;
        std::fs::remove_file(&out)?;
        let gains = n <= POST_FILTER_MAX_Q;
        assert_eq!(dump.len(), frames * (width + if gains { bins } else { 0 }), "q{n}");
        let (head, g) = dump.split_at(frames * width);
        let got = synthesis.render_head(head, gains.then_some(g))?;
        let cut = tier(&all[start * CODEBOOKS..(start + frames) * CODEBOOKS], n);
        assert!(same_bits(&got, &d.decode(&cut, n)?), "q{n}");
    }
    assert!(synthesis.render(&[0.0; 10], 1).is_err());
    assert!(synthesis.render_head(&vec![0.0; 2050], Some(&[0.0; 5])).is_err());
    Ok(())
}

fn table() -> Result<HqModel> {
    HqModel::from_table(&std::fs::read(root().join("models/cx2_dac44.ecxm"))?)
}

#[test]
fn streaming_decodes_equal_the_whole_file_bit_for_bit() -> Result<()> {
    for (d, _) in fixtures()? {
        streams_equal_the_whole_file(&d)?;
    }
    Ok(())
}

fn streams_equal_the_whole_file(d: &VocosDecoder) -> Result<()> {
    let table = table()?;
    let frames = 2100;
    let info = DacInfo {
        codebook_hash: d.codebook_hash(),
        table_hash: table.hash(),
        layout: ChannelLayout::LeftRight,
        codebooks: vec![9, 5],
        looped: false,
        pre_skip: 300,
        page_length: pico::DEFAULT_PAGE_FRAMES,
        audio_length: frames * HOP - 77,
        end_trim: 700,
        length_in_header: true,
        output_gain: 0,
        tags: Vec::new(),
    };
    let channels = vec![codes(frames, 9, 3), codes(frames, 5, 4)];
    let bytes = pico::write_dac_parametric(&info, &table, &channels, &[])?;
    let left = d.decode(&channels[0], 9)?;
    let right = d.decode(&channels[1], 5)?;
    let playable = info.playable_samples();
    let want: Vec<f32> = (300..300 + playable)
        .flat_map(|t| [left[t], right[t]])
        .collect();
    let dyn_d: &dyn HqDecoder = d;
    for start in [0, 777, playable - 1] {
        for units in [1, 3, usize::MAX] {
            let mut s = HqStream::new(DacStream::parse(&bytes)?, &table, dyn_d, start)?;
            let mut got = Vec::new();
            while let Some((_, audio)) = s.decode_next(units)? {
                got.extend_from_slice(audio.data());
            }
            assert!(
                same_bits(&got, &want[start * 2..]),
                "start {start}, {units} units: {} of {} samples",
                got.len() / 2,
                playable - start
            );
        }
    }
    Ok(())
}
