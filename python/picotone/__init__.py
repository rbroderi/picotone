"""picotone: encode float PCM to ``.pico`` files and read their headers.

    import numpy as np
    import picotone

    models = picotone.Models.load()          # finds the weights and tables
    picotone.encode(models, pcm, 44100, "song.pico", loop=True,
                    tags={"TITLE": "Song"})
    picotone.info("song.pico")               # {"duration": ..., "loop": True, ...}

``Models.load`` looks in ``$PICOTONE_WEIGHTS`` and ``$PICOTONE_TABLES``, then
the picotone project's ``weights/`` and ``models/`` (the Git LFS files must be
pulled). Failures raise :class:`PicotoneError`.
"""

from __future__ import annotations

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

    ``pcm`` is frames x channels (a 1-D array is mono), converted to float32.
    The options are ``picotone encode``'s: ``preset`` (``music24``,
    ``music12`` or ``music6``, EnCodec 48 kHz), ``fast`` (EnCodec instead of
    HQ), ``loop`` (a seamless loop) and ``tags`` (one ``--tag KEY=value``
    each). Any sample rate and channel count works; the audio is converted as
    the command line converts a file's. The GIL is released while encoding.
    """
    array = np.ascontiguousarray(pcm, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise PicotoneError(f"pcm must be frames x channels, not {array.ndim}-D")
    pairs = None if tags is None else [(str(k), str(v)) for k, v in tags.items()]
    _encode(
        models,
        array,
        int(rate),
        os.fspath(path),
        preset=preset,
        fast=fast,
        loop=loop,
        tags=pairs,
    )


def info(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a ``.pico`` file's headers, as ``picotone info`` does.

    Keys: ``codec`` (``hq``, ``encodec-48k`` or ``encodec-24k``), ``rate``,
    ``channels``, ``samples``, ``duration`` (seconds), ``codebooks``,
    ``loop``, ``layered`` (an HQ ``.picol`` layer next to it fits) and
    ``tags`` (a dict).
    """
    return _info(os.fspath(path))
