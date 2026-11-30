"""picotone: encode PCM to ``.pico`` files and read their headers.

    import numpy as np
    import picotone

    models = picotone.Models.load()          # or Models.load(weights_dir, tables_dir)
    picotone.encode(models, pcm, 44100, "song.pico", loop=True,
                    tags={"TITLE": "Song"})
    picotone.info("song.pico")               # {"duration": ..., "loop": True, ...}

``Models.load`` takes the folders as arguments, else ``$PICOTONE_WEIGHTS`` and
``$PICOTONE_TABLES``, else the ``weights/`` and ``models/`` of the picotone
checkout the package was built from, when they hold the real (Git LFS) files.
Failures raise :class:`PicotoneError`.
"""

from __future__ import annotations

import operator
import os
from collections.abc import Mapping
from typing import Any

import numpy as np

from picotone._picotone import Models, PicotoneError, __version__
from picotone._picotone import encode as _encode
from picotone._picotone import info as _info

__all__ = ["Models", "PicotoneError", "__version__", "encode", "info"]


def encode(
    models: Models,
    pcm: Any,
    rate: int,
    path: str | os.PathLike[str],
    *,
    preset: str | None = None,
    fast: bool = False,
    loop: bool = False,
    tags: Mapping[str, str] | None = None,
) -> None:
    """Encode ``pcm`` at ``rate`` Hz to the ``.pico`` file ``path``.

    ``pcm`` is frames x channels (shape ``(frames, channels)``; a 1-D array is
    mono). Floating-point samples are taken as they are (full scale is 1.0)
    and converted to float32. int16 and int32 samples are scaled to full
    scale (divided by 32768 and 2147483648); other integer, boolean and
    complex dtypes are refused. An array with more than 2 channels and fewer
    frames than channels is refused as transposed (pass ``pcm.T``).

    The options are ``picotone encode``'s: ``preset`` (``music24``,
    ``music12`` or ``music6``, EnCodec 48 kHz), ``fast`` (EnCodec instead of
    HQ), ``loop`` (a seamless loop) and ``tags`` (one ``--tag KEY=value``
    each). Any sample rate works, and the audio is converted as the command
    line converts a file's (beyond 2 channels, the first two are kept). The
    GIL is released while encoding.

    The file is written beside ``path`` under a temporary name and renamed
    over it, so a failure leaves an existing file as it was. Every bad value
    (dtype, shape, rate, preset, tags, NaN samples) and every encode failure
    raises :class:`PicotoneError`.
    """
    array = _float_pcm(pcm)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise PicotoneError(
            f"pcm must be frames x channels (2-D) or mono (1-D), not {array.ndim}-D"
        )
    frames, channels = array.shape
    if channels > 2 and frames < channels:
        raise PicotoneError(
            f"pcm must be frames x channels, but its shape ({frames}, {channels}) has more "
            "channels than frames: pass pcm.T"
        )
    try:
        rate = operator.index(rate)
    except TypeError:
        raise PicotoneError(f"rate must be an integer number of Hz, not {rate!r}") from None
    pairs = None if tags is None else [(str(k), str(v)) for k, v in tags.items()]
    _encode(
        models,
        array,
        rate,
        os.fspath(path),
        preset=preset,
        fast=fast,
        loop=loop,
        tags=pairs,
    )


_INT_SCALE = {np.dtype(np.int16): 32768.0, np.dtype(np.int32): 2147483648.0}


def _float_pcm(pcm: Any) -> np.ndarray:
    """``pcm`` as a C-ordered float32 array (see :func:`encode`)."""
    array = np.asarray(pcm)
    if array.dtype.kind == "f":
        return np.ascontiguousarray(array, dtype=np.float32)
    scale = _INT_SCALE.get(array.dtype.newbyteorder("="))
    if scale is not None:
        return np.ascontiguousarray(array.astype(np.float64) / scale, dtype=np.float32)
    raise PicotoneError(
        f"pcm has dtype {array.dtype}: pass floating-point samples (full scale 1.0), "
        "int16 or int32"
    )


def info(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a ``.pico`` file's headers, as ``picotone info`` does.

    Keys: ``codec`` (``hq``, ``encodec-48k`` or ``encodec-24k``), ``rate``,
    ``channels``, ``samples``, ``duration`` (seconds), ``codebooks``,
    ``loop``, ``layered`` (an HQ ``.picol`` layer next to it fits) and
    ``tags`` (a dict). A missing or unreadable file raises
    :class:`PicotoneError`.
    """
    return _info(os.fspath(path))
