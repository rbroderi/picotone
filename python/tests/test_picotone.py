"""Tests of the picotone Python bindings.

The encode tests need the weights and tables (``$PICOTONE_WEIGHTS`` and
``$PICOTONE_TABLES``, or the built-in checkout's ``weights/`` and ``models/``
with the Git LFS files fetched); without them they are skipped.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

import picotone
from picotone import _picotone


def sine(seconds: float, rate: int, channels: int, freq: float = 440.0) -> np.ndarray:
    """A quiet sine, frames x channels, a different pitch in each channel."""
    t = np.arange(int(seconds * rate), dtype=np.float64) / rate
    columns = [0.3 * np.sin(2 * np.pi * freq * (c + 1) * t) for c in range(channels)]
    return np.stack(columns, axis=1).astype(np.float32)


@pytest.fixture(scope="module")
def models() -> picotone.Models:
    try:
        return picotone.Models.load()
    except picotone.PicotoneError as e:
        pytest.skip(f"no picotone weights: {e}")


def test_module_api() -> None:
    assert isinstance(picotone.__version__, str) and picotone.__version__
    assert issubclass(picotone.PicotoneError, Exception)
    for name in ("Models", "PicotoneError", "encode", "info", "__version__"):
        assert hasattr(picotone, name)


def test_models_are_cached(models: picotone.Models) -> None:
    again = picotone.Models.load(models.weights_dir, models.tables_dir)
    assert again is models
    assert Path(models.weights_dir).is_dir()
    assert "Models(" in repr(models)
    for shown in (models.weights_dir, models.tables_dir, repr(models)):
        assert "\\\\?\\" not in shown and "\\?\\" not in shown


def test_round_trip_hq(models: picotone.Models, tmp_path: Path) -> None:
    path = tmp_path / "sine.pico"
    picotone.encode(models, sine(1.5, 44100, 1), 44100, path)
    assert path.stat().st_size > 0
    meta = picotone.info(path)
    assert meta["codec"] == "hq"
    assert meta["rate"] == 44100
    assert meta["channels"] == 1
    assert meta["duration"] == pytest.approx(1.5, abs=0.01)
    assert meta["samples"] == round(meta["duration"] * meta["rate"])
    assert meta["loop"] is False
    assert meta["layered"] is False
    assert meta["tags"] == {}


def test_mono_1d_and_float64_input(models: picotone.Models, tmp_path: Path) -> None:
    path = tmp_path / "mono.pico"
    pcm = sine(1.0, 24000, 1)[:, 0].astype(np.float64)
    picotone.encode(models, pcm, 24000, str(path), fast=True)
    meta = picotone.info(str(path))
    assert meta["codec"] == "encodec-24k"
    assert meta["channels"] == 1
    assert meta["duration"] == pytest.approx(1.0, abs=0.01)


def test_loop_and_tags(models: picotone.Models, tmp_path: Path) -> None:
    path = tmp_path / "loop.pico"
    tags = {"TITLE": "Sine = A", "ARTIST": "picotone tests"}
    picotone.encode(models, sine(2.0, 44100, 2), 44100, path, loop=True, tags=tags)
    meta = picotone.info(path)
    assert meta["loop"] is True
    assert meta["tags"] == tags
    assert meta["channels"] == 2
    assert meta["duration"] == pytest.approx(2.0, abs=0.01)


def test_fast_preset_loop(models: picotone.Models, tmp_path: Path) -> None:
    path = tmp_path / "preset.pico"
    picotone.encode(
        models,
        sine(2.0, 48000, 2),
        48000,
        path,
        preset="music12",
        loop=True,
        tags={"TITLE": "x"},
    )
    meta = picotone.info(path)
    assert meta["codec"] == "encodec-48k"
    assert meta["codebooks"] == 8
    assert meta["channels"] == 2
    assert meta["loop"] is True
    assert meta["tags"] == {"TITLE": "x"}


def test_missing_weights(tmp_path: Path) -> None:
    with pytest.raises(picotone.PicotoneError, match="dac44_stftenc.safetensors"):
        picotone.Models.load(tmp_path, tmp_path)


def test_lfs_pointer_weights(tmp_path: Path) -> None:
    pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n"
    (tmp_path / "dac44_stftenc.safetensors").write_text(pointer)
    with pytest.raises(picotone.PicotoneError, match="LFS pointer"):
        picotone.Models.load(tmp_path, tmp_path)


def test_variables_and_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PICOTONE_WEIGHTS", str(tmp_path))
    monkeypatch.setenv("PICOTONE_TABLES", str(tmp_path))
    with pytest.raises(picotone.PicotoneError) as caught:
        picotone.Models.load()
    message = str(caught.value)
    assert "\\?\\" not in message
    assert f"folder {tmp_path.resolve()};" in message
    assert "dac44_stftenc.safetensors" in message
    assert str(tmp_path.resolve()) in message or str(tmp_path) in message
    assert "weights_dir" in message and "PICOTONE_WEIGHTS" in message


def test_transposed_input(models: picotone.Models, tmp_path: Path) -> None:
    pcm = sine(0.5, 44100, 2).T  # channels x frames: the wrong way round
    with pytest.raises(picotone.PicotoneError, match=r"pcm\.T"):
        picotone.encode(models, pcm, 44100, tmp_path / "t.pico")
    with pytest.raises(picotone.PicotoneError, match=r"pcm\.T"):
        _picotone.encode(models, np.ascontiguousarray(pcm), 44100, str(tmp_path / "u.pico"))
    assert not any(tmp_path.iterdir())


def test_more_channels_keep_two(models: picotone.Models, tmp_path: Path) -> None:
    path = tmp_path / "three.pico"
    picotone.encode(models, sine(1.0, 44100, 3), 44100, path)
    assert picotone.info(path)["channels"] == 2


def test_integer_pcm(models: picotone.Models, tmp_path: Path) -> None:
    from picotone import _float_pcm

    half = _float_pcm(np.array([[16384, -16384]], dtype=np.int16))
    assert half.dtype == np.float32 and np.allclose(half, [[0.5, -0.5]])
    big = _float_pcm(np.array([[1 << 30]], dtype=">i4"))
    assert np.allclose(big, [[0.5]])
    for dtype in (np.int8, np.uint8, np.int64, np.uint16, np.bool_, np.complex64):
        with pytest.raises(picotone.PicotoneError, match="dtype"):
            picotone.encode(models, np.zeros((100, 1), dtype), 44100, tmp_path / "x.pico")
    path = tmp_path / "int.pico"
    pcm = (sine(1.0, 44100, 1) * 32767).astype(np.int16)
    picotone.encode(models, pcm, 44100, path)
    assert picotone.info(path)["duration"] == pytest.approx(1.0, abs=0.01)


def test_fortran_order(models: picotone.Models, tmp_path: Path) -> None:
    pcm = np.asfortranarray(sine(1.0, 44100, 2))
    assert not pcm.flags.c_contiguous
    picotone.encode(models, pcm, 44100, tmp_path / "f.pico")
    _picotone.encode(models, pcm, 44100, str(tmp_path / "g.pico"))
    assert (tmp_path / "f.pico").read_bytes() == (tmp_path / "g.pico").read_bytes()
    assert picotone.info(tmp_path / "g.pico")["channels"] == 2


def test_failure_keeps_the_old_file(models: picotone.Models, tmp_path: Path) -> None:
    path = tmp_path / "old.pico"
    path.write_bytes(b"old")
    bad = sine(0.5, 44100, 1)
    bad[10, 0] = np.nan
    with pytest.raises(picotone.PicotoneError, match="NaN"):
        picotone.encode(models, bad, 44100, path)
    assert path.read_bytes() == b"old"
    # A folder in the way: the encode runs, the rename fails, nothing is left.
    blocked = tmp_path / "blocked.pico"
    blocked.mkdir()
    with pytest.raises(picotone.PicotoneError, match="blocked.pico"):
        picotone.encode(models, sine(0.5, 44100, 1), 44100, blocked)
    assert blocked.is_dir()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["blocked.pico", "old.pico"]
    # A good encode replaces the file.
    picotone.encode(models, sine(0.5, 44100, 1), 44100, path)
    assert picotone.info(path)["codec"] == "hq"


def test_raw_api_errors(models: picotone.Models, tmp_path: Path) -> None:
    pcm = sine(0.5, 44100, 1)
    target = str(tmp_path / "r.pico")
    for rate in (-44100, 0, 1 << 40):
        with pytest.raises(picotone.PicotoneError, match="sample rate"):
            _picotone.encode(models, pcm, rate, target)
    with pytest.raises(picotone.PicotoneError, match="rate"):
        picotone.encode(models, pcm, -1, target)
    with pytest.raises(picotone.PicotoneError, match="rate"):
        picotone.encode(models, pcm, 44100.5, target)
    for wrong in (pcm.astype(np.float64), pcm[:, 0], [[0.0]]):
        with pytest.raises(picotone.PicotoneError, match="float32"):
            _picotone.encode(models, wrong, 44100, target)
    assert not any(tmp_path.iterdir())


def test_bad_options(models: picotone.Models, tmp_path: Path) -> None:
    pcm = sine(0.5, 44100, 1)
    with pytest.raises(picotone.PicotoneError, match="preset"):
        picotone.encode(models, pcm, 44100, tmp_path / "a.pico", preset="music99")
    with pytest.raises(picotone.PicotoneError, match="tag key"):
        picotone.encode(models, pcm, 44100, tmp_path / "b.pico", tags={"A=B": "x"})
    with pytest.raises(picotone.PicotoneError, match="empty"):
        picotone.encode(models, np.zeros((0, 1), np.float32), 44100, tmp_path / "c.pico")
    with pytest.raises(picotone.PicotoneError):
        picotone.encode(models, np.zeros((2, 2, 2), np.float32), 44100, tmp_path / "d.pico")
    assert not any(tmp_path.iterdir())


def test_info_errors(tmp_path: Path) -> None:
    with pytest.raises(picotone.PicotoneError, match="reading"):
        picotone.info(tmp_path / "missing.pico")
    junk = tmp_path / "junk.pico"
    junk.write_bytes(b"not an ogg file")
    with pytest.raises(picotone.PicotoneError):
        picotone.info(junk)


def test_encode_releases_the_gil(models: picotone.Models, tmp_path: Path) -> None:
    pcm = sine(3.0, 44100, 2)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            picotone.encode(models, pcm, 44100, tmp_path / "gil.pico")
        except BaseException as e:  # noqa: BLE001 - reported below
            errors.append(e)

    worker = threading.Thread(target=run)
    ticks = 0
    start = time.perf_counter()
    worker.start()
    while worker.is_alive():
        ticks += 1
        time.sleep(0.001)
    elapsed = time.perf_counter() - start
    worker.join()
    assert not errors
    # With the GIL held for the whole encode this loop could not run.
    assert elapsed < 0.05 or ticks > 10
