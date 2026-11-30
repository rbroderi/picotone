from typing import Any

import numpy as np
import numpy.typing as npt

__version__: str

class PicotoneError(Exception): ...

class Models:
    @staticmethod
    def load(weights_dir: str | None = None, tables_dir: str | None = None) -> Models: ...
    @property
    def weights_dir(self) -> str: ...
    @property
    def tables_dir(self) -> str: ...

def encode(
    models: Models,
    pcm: npt.NDArray[np.float32],
    rate: int,
    path: str,
    *,
    preset: str | None = None,
    fast: bool = False,
    loop: bool = False,
    tags: list[tuple[str, str]] | None = None,
) -> None: ...
def info(path: str) -> dict[str, Any]: ...
