//! Python bindings for picotone: the `picotone._picotone` extension module,
//! which the `picotone` package re-exports.
//!
//! - [`Models::load`] finds the weights and cx2 tables (as the command line
//!   does, or from the folders given), checks that every file is there and is
//!   not a Git LFS pointer, and returns one shared [`picotone::encode::Models`]
//!   per pair of folders for the life of the process. The networks load on
//!   the first encode that needs them and are kept.
//! - [`encode`] codes float PCM to a `.pico` file with `picotone encode`'s
//!   preset, `--fast`, `--loop` and `--tag`, with the GIL released.
//! - [`info`] reads a file's headers, as `picotone info` does.
//!
//! Failures raise `picotone.PicotoneError`.

use std::collections::HashMap;
use std::ffi::OsString;
use std::io::Read as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use numpy::PyReadonlyArray2;
use picotone::audio::Audio;
use picotone::encode::{self, Options};
use picotone::pico::{self, Codec, DacStream, Stream};
use picotone::{ModelKind, dac};
use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::PyDict;

create_exception!(
    picotone,
    PicotoneError,
    PyException,
    "A picotone failure: missing weights or tables, bad options, or a file that cannot be read."
);

/// Turns an error into a `PicotoneError` with its whole chain of causes.
#[expect(clippy::needless_pass_by_value, reason = "used as map_err(error)")]
fn error(error: anyhow::Error) -> PyErr {
    PicotoneError::new_err(format!("{error:#}"))
}

/// The start of a Git LFS pointer file, which stands in for a weights file
/// whose content was never pulled.
const LFS_POINTER: &[u8] = b"version https://git-lfs";

/// Checks that `dir` holds each of `names`, and that none is an LFS pointer.
fn check_files(dir: &Path, names: &[&str], what: &str) -> Result<()> {
    for name in names {
        let path = dir.join(name);
        ensure!(
            path.is_file(),
            "{name} not found in the picotone {what} folder {}",
            dir.display()
        );
        let mut head = [0_u8; LFS_POINTER.len()];
        let mut file =
            std::fs::File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let read = file
            .read(&mut head)
            .with_context(|| format!("reading {}", path.display()))?;
        ensure!(
            head.get(..read) != Some(LFS_POINTER),
            "{name} in {} is a Git LFS pointer, not the file (the LFS files were not fetched)",
            dir.display()
        );
    }
    Ok(())
}

/// Every weights and tables file an encode may need.
fn check_data(weights: &Path, tables: &Path) -> Result<()> {
    let mut weight_files = vec![
        encode::hq::ENCODER_FILE.to_owned(),
        encode::hq::QUANTIZER_FILE.to_owned(),
        encode::hq::DECODER_FILE.to_owned(),
    ];
    for kind in [ModelKind::Mono24k, ModelKind::Stereo48k] {
        weight_files.push(format!("{}.json", kind.name()));
        weight_files.push(format!("{}.safetensors", kind.name()));
    }
    let names = weight_files.iter().map(String::as_str).collect::<Vec<_>>();
    check_files(weights, &names, "weights")?;
    check_files(
        tables,
        &[
            encode::hq::TABLE_FILE,
            encode::default_table(ModelKind::Mono24k),
            encode::default_table(ModelKind::Stereo48k),
        ],
        "tables",
    )
}

/// The loaded networks and cx2 tables, shared by every encode that uses them.
#[pyclass(module = "picotone", frozen)]
#[derive(Debug)]
struct Models {
    inner: Arc<Mutex<encode::Models>>,
    weights: PathBuf,
    tables: PathBuf,
}

/// The `Models` already loaded in this process, by their folders.
type Cache = Mutex<HashMap<(PathBuf, PathBuf), Py<Models>>>;

static CACHE: OnceLock<Cache> = OnceLock::new();

/// `path` made absolute where it exists, so two spellings share one entry,
/// and without Windows' `\\?\` prefix where the path does not need it (so
/// messages and `Models.weights_dir` show an ordinary path).
fn canonical(path: &Path) -> PathBuf {
    dunce::canonicalize(path).unwrap_or_else(|_| dunce::simplified(path).to_path_buf())
}

/// What to do when the weights or tables are not usable.
const DATA_HINT: &str = "pass weights_dir and tables_dir to picotone.Models.load, or set \
                         PICOTONE_WEIGHTS and PICOTONE_TABLES, to folders holding the real files \
                         (a picotone checkout's weights/ and models/ with the Git LFS files fetched)";

/// The folder an argument names, else `$var`, else `name` in the picotone
/// checkout this package was built from (the built-in fallback, which a
/// package built from a uv git source finds in uv's cache, usually without
/// its LFS files). The flag is true for the fallback.
fn folder(explicit: Option<&Path>, var: &str, name: &str) -> (PathBuf, bool) {
    if let Some(dir) = explicit {
        return (dir.to_path_buf(), false);
    }
    if let Some(dir) = std::env::var_os(var).filter(|v| !v.is_empty()) {
        return (PathBuf::from(dir), false);
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dir = root.parent().unwrap_or(root).join(name);
    (dir, true)
}

/// The models' folders, checked (see [`check_data`]).
fn data_folders(weights: Option<&Path>, tables: Option<&Path>) -> Result<(PathBuf, PathBuf)> {
    let (weights, weights_fallback) = folder(weights, "PICOTONE_WEIGHTS", "weights");
    let (tables, tables_fallback) = folder(tables, "PICOTONE_TABLES", "models");
    let (weights, tables) = (canonical(&weights), canonical(&tables));
    if let Err(problem) = check_data(&weights, &tables) {
        let fallback = if weights_fallback || tables_fallback {
            "no folder was given and the built-in fallback is not usable: "
        } else {
            ""
        };
        bail!("{fallback}{problem:#}; {DATA_HINT}");
    }
    Ok((weights, tables))
}

#[pymethods]
impl Models {
    /// Finds the weights and cx2 tables and returns the models for them.
    ///
    /// `weights_dir` defaults to `$PICOTONE_WEIGHTS`, `tables_dir` to
    /// `$PICOTONE_TABLES`; without either, the `weights/` and `models/` of the
    /// checkout the package was built from, when they hold the real files.
    /// The result is cached per pair of folders for the process.
    #[staticmethod]
    #[pyo3(signature = (weights_dir = None, tables_dir = None))]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "pyo3 extracts owned arguments"
    )]
    fn load(
        py: Python<'_>,
        weights_dir: Option<PathBuf>,
        tables_dir: Option<PathBuf>,
    ) -> PyResult<Py<Self>> {
        let (weights, tables) =
            data_folders(weights_dir.as_deref(), tables_dir.as_deref()).map_err(error)?;
        let cache = CACHE.get_or_init(Cache::default);
        let key = (weights.clone(), tables.clone());
        if let Some(models) = cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
        {
            return Ok(models.clone_ref(py));
        }
        let models = Py::new(
            py,
            Self {
                inner: Arc::new(Mutex::new(encode::Models::new(
                    weights.clone(),
                    tables.clone(),
                ))),
                weights,
                tables,
            },
        )?;
        let mut cached = cache.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(cached.entry(key).or_insert(models).clone_ref(py))
    }

    /// The weights folder.
    #[getter]
    fn weights_dir(&self) -> String {
        self.weights.to_string_lossy().into_owned()
    }

    /// The cx2 tables folder.
    #[getter]
    fn tables_dir(&self) -> String {
        self.tables.to_string_lossy().into_owned()
    }

    fn __repr__(&self) -> String {
        format!(
            "Models(weights_dir={:?}, tables_dir={:?})",
            self.weights_dir(),
            self.tables_dir()
        )
    }
}

/// Encodes `pcm` (a float32 `NumPy` array, frames x channels, at `rate` Hz) to
/// the `.pico` file `path`, as `picotone encode` would with `--preset`,
/// `--fast`, `--loop` and a `--tag` per `(key, value)`. The GIL is released
/// while it runs.
///
/// Bad values (another dtype or shape, a rate under 1, bad options, NaN
/// samples) raise `PicotoneError`, as do encode failures and panics. The file
/// is written to a temporary name beside `path` and renamed over it, so a
/// failure leaves an existing file as it was.
#[pyfunction]
#[pyo3(name = "encode", signature = (models, pcm, rate, path, *, preset = None, fast = false, r#loop = false, tags = None))]
#[expect(
    clippy::too_many_arguments,
    reason = "the options of `picotone encode`"
)]
#[expect(
    clippy::needless_pass_by_value,
    reason = "pyo3 extracts owned arguments"
)]
fn encode_file(
    py: Python<'_>,
    models: PyRef<'_, Models>,
    pcm: &Bound<'_, PyAny>,
    rate: i64,
    path: PathBuf,
    preset: Option<String>,
    fast: bool,
    r#loop: bool,
    tags: Option<Vec<(String, String)>>,
) -> PyResult<()> {
    let options = options(preset.as_deref(), fast, r#loop, tags.as_deref()).map_err(error)?;
    let rate = u32::try_from(rate).ok().filter(|&r| r > 0).ok_or_else(|| {
        error(anyhow!(
            "the sample rate must be a positive number of Hz, not {rate}"
        ))
    })?;
    let pcm = pcm.extract::<PyReadonlyArray2<'_, f32>>().map_err(|_| {
        error(anyhow!(
            "pcm must be a 2-D float32 NumPy array, frames x channels (picotone.encode converts \
             other arrays)"
        ))
    })?;
    let audio = audio(&pcm, rate).map_err(error)?;
    drop(pcm);
    let inner = Arc::clone(&models.inner);
    let (weights, tables) = (models.weights.clone(), models.tables.clone());
    drop(models);
    py.detach(move || {
        guarded(|| {
            let mut models = lock_models(&inner, &weights, &tables);
            let encoded = encode::encode(&mut models, audio, &options, &mut |_| {})?;
            drop(models);
            write_replacing(&path, &encoded.bytes)
        })
    })
    .map_err(error)
}

/// Runs `f`, turning a panic into an error.
fn guarded<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => result,
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "no message".to_owned());
            bail!("picotone panicked: {message}")
        }
    }
}

/// Locks the models. When an encode panicked while holding them they may be
/// half loaded, so they start again empty (the networks reload on next use).
fn lock_models<'a>(
    inner: &'a Mutex<encode::Models>,
    weights: &Path,
    tables: &Path,
) -> MutexGuard<'a, encode::Models> {
    match inner.lock() {
        Ok(models) => models,
        Err(poisoned) => {
            let mut models = poisoned.into_inner();
            *models = encode::Models::new(weights.to_path_buf(), tables.to_path_buf());
            inner.clear_poison();
            models
        }
    }
}

/// Numbers the temporary files of this process.
static TEMP_COUNT: AtomicU64 = AtomicU64::new(0);

/// Writes `bytes` to a temporary file beside `path`, then renames it over
/// `path`; on failure the temporary file is removed and `path` is untouched.
fn write_replacing(path: &Path, bytes: &[u8]) -> Result<()> {
    let name = path
        .file_name()
        .with_context(|| format!("{} is not a file path", path.display()))?;
    let mut temp_name = OsString::from(".");
    temp_name.push(name);
    temp_name.push(format!(
        ".{}-{}.tmp",
        std::process::id(),
        TEMP_COUNT.fetch_add(1, Ordering::Relaxed)
    ));
    let temp = path.with_file_name(temp_name);
    let result = std::fs::write(&temp, bytes)
        .with_context(|| format!("writing {}", temp.display()))
        .and_then(|()| {
            std::fs::rename(&temp, path).with_context(|| format!("replacing {}", path.display()))
        });
    if result.is_err() {
        drop(std::fs::remove_file(&temp));
    }
    result
}

/// The encode options from the keyword arguments.
fn options(
    preset: Option<&str>,
    fast: bool,
    looped: bool,
    tags: Option<&[(String, String)]>,
) -> Result<Options> {
    let mut options = Options {
        fast,
        looped,
        ..Options::default()
    };
    if let Some(preset) = preset {
        options.set("preset", preset)?;
    }
    for (key, value) in tags.unwrap_or_default() {
        ensure!(
            !key.is_empty() && !key.contains('='),
            "tag key {key:?} must be non-empty and without '='"
        );
        options.add_tag(&format!("{key}={value}"))?;
    }
    Ok(options)
}

/// The audio, one vector per channel, from a frames x channels array.
fn audio(pcm: &PyReadonlyArray2<'_, f32>, rate: u32) -> Result<Audio> {
    let view = pcm.as_array();
    let (frames, channels) = view.dim();
    ensure!(rate > 0, "the sample rate is 0");
    ensure!(channels > 0, "the audio has no channels");
    ensure!(frames > 0, "the audio is empty");
    ensure!(
        channels <= 2 || channels <= frames,
        "pcm must be frames x channels, but its shape ({frames}, {channels}) has more channels \
         than frames: pass pcm.T"
    );
    ensure!(
        view.iter().all(|s| s.is_finite()),
        "the audio holds NaN or infinite samples"
    );
    Ok(Audio {
        sample_rate: rate,
        channels: view.columns().into_iter().map(|c| c.to_vec()).collect(),
    })
}

/// What `info` reports.
#[derive(Debug)]
struct Summary {
    codec: &'static str,
    rate: u32,
    channels: usize,
    samples: usize,
    codebooks: usize,
    looped: bool,
    layered: bool,
    tags: Vec<String>,
}

/// Reads the headers of the `.pico` file at `path` (and an HQ file's
/// `.picol` layer next to it, when it fits).
fn summarize(path: &Path) -> Result<Summary> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(match pico::codec_of(&bytes)? {
        Codec::Dac44 => {
            let mut stream = DacStream::parse(&bytes).context("reading the HQ stream")?;
            let layer = path.with_extension("picol");
            if layer != path && layer.is_file() {
                // A layer from another encode is left out, as `picotone info` does.
                if let Ok(layer) = std::fs::read(&layer) {
                    drop(stream.attach_layer(&layer));
                }
            }
            let info = &stream.info;
            Summary {
                codec: "hq",
                rate: dac::SAMPLE_RATE,
                channels: info.layout.output_channels(),
                samples: info.playable_samples(),
                codebooks: info.codebooks.first().copied().unwrap_or(0),
                looped: info.looped,
                layered: stream.has_layer(),
                tags: info.tags.clone(),
            }
        }
        Codec::Encodec(kind) => {
            let info = Stream::parse(&bytes)?.info;
            let (codec, rate, channels) = match kind {
                ModelKind::Stereo48k => ("encodec-48k", 48_000, 2),
                ModelKind::Mono24k => ("encodec-24k", 24_000, 1),
            };
            Summary {
                codec,
                rate,
                channels,
                samples: info.playable_samples(),
                codebooks: info.num_codebooks,
                looped: info.looped,
                layered: false,
                tags: info.tags,
            }
        }
    })
}

/// Reads the headers of a `.pico` file, as `picotone info` does: a dict of
/// `codec`, `rate`, `channels`, `samples`, `duration` (seconds), `codebooks`,
/// `loop`, `layered` and `tags` (a dict; a repeated key keeps its last value).
#[pyfunction]
#[expect(
    clippy::needless_pass_by_value,
    reason = "pyo3 extracts owned arguments"
)]
fn info(py: Python<'_>, path: PathBuf) -> PyResult<Bound<'_, PyDict>> {
    let summary = py.detach(|| summarize(&path)).map_err(error)?;
    let tags = PyDict::new(py);
    for tag in &summary.tags {
        let Some((key, value)) = tag.split_once('=') else {
            return Err(error(anyhow::anyhow!("tag {tag:?} is not KEY=value")));
        };
        tags.set_item(key, value)?;
    }
    let seconds = picotone::config::to_f64(summary.samples) / f64::from(summary.rate);
    let dict = PyDict::new(py);
    dict.set_item("codec", summary.codec)?;
    dict.set_item("rate", summary.rate)?;
    dict.set_item("channels", summary.channels)?;
    dict.set_item("samples", summary.samples)?;
    dict.set_item("duration", seconds)?;
    dict.set_item("codebooks", summary.codebooks)?;
    dict.set_item("loop", summary.looped)?;
    dict.set_item("layered", summary.layered)?;
    dict.set_item("tags", tags)?;
    Ok(dict)
}

/// The extension module.
#[pymodule]
#[pyo3(name = "_picotone")]
fn picotone_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("PicotoneError", m.py().get_type::<PicotoneError>())?;
    m.add_class::<Models>()?;
    m.add_function(wrap_pyfunction!(encode_file, m)?)?;
    m.add_function(wrap_pyfunction!(info, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_paths_have_no_verbatim_prefix() -> Result<()> {
        let here = canonical(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"));
        ensure!(here.is_absolute() && here.ends_with("src"));
        ensure!(
            !here.to_string_lossy().starts_with(r"\\?\"),
            "{}",
            here.display()
        );
        ensure!(canonical(&here.join("..").join("src")) == here);
        Ok(())
    }

    #[test]
    fn the_wheel_licence_files_match_the_repository() -> Result<()> {
        let here = Path::new(env!("CARGO_MANIFEST_DIR"));
        for name in ["LICENSE", "THIRD_PARTY_NOTICES.md"] {
            let copy = std::fs::read(here.join(name))?;
            let original = std::fs::read(here.join("..").join(name))?;
            ensure!(
                copy == original,
                "python/{name} differs from ../{name}: copy it again"
            );
        }
        Ok(())
    }

    #[test]
    #[expect(clippy::panic, reason = "the panic is the test")]
    fn panics_become_errors() -> Result<()> {
        let text = guarded::<()>(|| panic!("boom"));
        ensure!(format!("{:#}", text.err().context("no error")?).contains("panicked: boom"));
        let owned = guarded::<()>(|| panic!("{}", String::from("owned")));
        ensure!(format!("{:#}", owned.err().context("no error")?).contains("owned"));
        ensure!(guarded(|| Ok(3))? == 3);
        Ok(())
    }

    #[test]
    fn a_poisoned_lock_starts_again() -> Result<()> {
        let dir = Path::new("unused");
        let inner = Arc::new(Mutex::new(encode::Models::new(
            dir.join("w"),
            dir.join("t"),
        )));
        let clone = Arc::clone(&inner);
        let poisoner = std::thread::spawn(move || {
            let _guard = clone.lock();
            std::panic::resume_unwind(Box::new("poison"));
        });
        ensure!(poisoner.join().is_err());
        ensure!(inner.is_poisoned());
        let models = lock_models(&inner, &dir.join("w2"), &dir.join("t2"));
        ensure!(models.weights() == dir.join("w2"));
        drop(models);
        ensure!(!inner.is_poisoned());
        Ok(())
    }

    #[test]
    fn writes_replace_or_leave_the_file() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("picotone-py-write-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let file = dir.join("a.pico");
        std::fs::write(&file, b"old")?;
        write_replacing(&file, b"new")?;
        let replaced = std::fs::read(&file)?;
        // A folder in the way: the rename fails and nothing is left behind.
        let blocked = dir.join("b.pico");
        std::fs::create_dir_all(&blocked)?;
        let failed = write_replacing(&blocked, b"x").is_err();
        let left = std::fs::read_dir(&dir)?.count();
        std::fs::remove_dir_all(&dir)?;
        ensure!(replaced == b"new" && failed && blocked.ends_with("b.pico") && left == 2);
        Ok(())
    }

    #[test]
    fn tags_need_a_key() -> Result<()> {
        let good = options(None, false, true, Some(&[("TITLE".into(), "a=b".into())]))?;
        ensure!(good.tags == ["TITLE=a=b"] && good.looped);
        let empty = options(None, false, false, Some(&[(String::new(), "x".into())]));
        ensure!(empty.is_err());
        let eq = options(None, false, false, Some(&[("A=B".into(), "x".into())]));
        ensure!(eq.is_err());
        Ok(())
    }

    #[test]
    fn presets_parse() -> Result<()> {
        ensure!(
            options(Some("music12"), false, false, None)?
                .preset
                .is_some()
        );
        if options(Some("music99"), false, false, None).is_ok() {
            bail!("an unknown preset was accepted");
        }
        Ok(())
    }

    #[test]
    fn lfs_pointers_are_caught() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("picotone-py-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join("a.safetensors"),
            "version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n",
        )?;
        let pointer = check_files(&dir, &["a.safetensors"], "weights");
        let missing = check_files(&dir, &["b.safetensors"], "weights");
        std::fs::remove_dir_all(&dir)?;
        ensure!(format!("{:#}", pointer.err().context("no error")?).contains("LFS pointer"));
        ensure!(format!("{:#}", missing.err().context("no error")?).contains("b.safetensors"));
        Ok(())
    }
}
