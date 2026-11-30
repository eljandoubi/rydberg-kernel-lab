"""Download the authors' feature files from Zenodo and check them against pinned checksums."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import IO

RECORD = "18016474"
URL = "https://zenodo.org/api/records/{record}/files/{name}/content"
DATASETS = ("MUTAG", "PTC_FM")
DURATIONS = (1, 2)
DETUNINGS = ("global", "local")

# (size in bytes, md5) read from the Zenodo record on 2026-11-30
FILES = {
    "MUTAG_1_microsec_global.zip": (17913354, "3e52a9195bddcfa76b148747a5f4a76b"),
    "MUTAG_1_microsec_local.zip": (17791732, "b37b4d77bd8f393ef9204f7cb82fc065"),
    "MUTAG_2_microsec_global.zip": (18735872, "41e2c6a8ce5f7c8e8ab4667fe7b28931"),
    "MUTAG_2_microsec_local.zip": (18682938, "b05b6e462eeab385d815613da8ef4690"),
    "PTC_FM_1_microsec_global.zip": (21320033, "52143fe95acf534ebe1df32bc8c192a2"),
    "PTC_FM_1_microsec_local.zip": (21302051, "9319d7f34898742bdc6c2333f7de3491"),
    "PTC_FM_2_microsec_global.zip": (22134051, "cd1dedc064363d63c5100f291880a152"),
    "PTC_FM_2_microsec_local.zip": (22174811, "2746a6939c1bb2931e678bc7220dac77"),
}


class ChecksumError(RuntimeError):
    pass


def archive_name(dataset: str, duration: int, detuning: str) -> str:
    return f"{dataset}_{duration}_microsec_{detuning}.zip"


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def open_url(url: str) -> IO[bytes]:
    """Open a URL; RYDKERNEL_NO_PROXY=1 connects directly instead of through a proxy."""
    if os.environ.get("RYDKERNEL_NO_PROXY"):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(url, timeout=120)
    return urllib.request.urlopen(url, timeout=120)


def is_valid(path: Path, size: int, md5: str) -> bool:
    return path.exists() and path.stat().st_size == size and md5_of(path) == md5


def fetch(
    work: Path,
    names: list[str] | None = None,
    files: dict[str, tuple[int, str]] = FILES,
    opener: Callable[[str], IO[bytes]] = open_url,
) -> list[Path]:
    """Download the named archives into work/raw, skipping the ones already valid."""
    target = work / "raw"
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in names or sorted(files):
        size, md5 = files[name]
        path = target / name
        if not is_valid(path, size, md5):
            part = path.with_suffix(".part")
            with opener(URL.format(record=RECORD, name=name)) as source, part.open("wb") as out:
                for block in iter(lambda: source.read(1 << 20), b""):
                    out.write(block)
            if not is_valid(part, size, md5):
                part.unlink()
                raise ChecksumError(f"{name}: size or md5 differs from the pinned values")
            part.rename(path)
        paths.append(path)
    return paths
