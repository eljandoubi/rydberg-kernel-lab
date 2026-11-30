import hashlib
import io
import re

import pytest

from rydkernel import fetch as fetch_module
from rydkernel.fetch import ChecksumError, archive_name, fetch, md5_of


def make_files(payloads):
    return {name: (len(data), hashlib.md5(data).hexdigest()) for name, data in payloads.items()}


class Counter:
    def __init__(self, payloads):
        self.payloads = payloads
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        name = url.split("/files/")[1].split("/content")[0]
        return io.BytesIO(self.payloads[name])


def test_archive_name_follows_the_zenodo_convention():
    assert archive_name("PTC_FM", 2, "local") == "PTC_FM_2_microsec_local.zip"


def test_pinned_files_cover_every_dataset_duration_and_detuning():
    assert len(fetch_module.FILES) == 8
    for dataset in fetch_module.DATASETS:
        for duration in fetch_module.DURATIONS:
            for detuning in fetch_module.DETUNINGS:
                assert archive_name(dataset, duration, detuning) in fetch_module.FILES
    for size, md5 in fetch_module.FILES.values():
        assert size > 0
        assert re.fullmatch(r"[0-9a-f]{32}", md5)


def test_fetch_downloads_verifies_and_skips_valid_files(tmp_path):
    payloads = {"a.zip": b"alpha" * 1000, "b.zip": b"beta"}
    files = make_files(payloads)
    opener = Counter(payloads)
    paths = fetch(tmp_path, files=files, opener=opener)
    assert [p.name for p in paths] == ["a.zip", "b.zip"]
    assert md5_of(paths[0]) == files["a.zip"][1]
    assert len(opener.urls) == 2
    assert opener.urls[0] == "https://zenodo.org/api/records/18016474/files/a.zip/content"
    fetch(tmp_path, files=files, opener=opener)
    assert len(opener.urls) == 2


def test_fetch_downloads_again_when_a_file_is_corrupt(tmp_path):
    payloads = {"a.zip": b"alpha"}
    files = make_files(payloads)
    opener = Counter(payloads)
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a.zip").write_bytes(b"wrong")
    fetch(tmp_path, files=files, opener=opener)
    assert (tmp_path / "raw" / "a.zip").read_bytes() == b"alpha"
    assert len(opener.urls) == 1


def test_fetch_refuses_a_wrong_checksum_and_leaves_no_file(tmp_path):
    files = {"a.zip": (5, hashlib.md5(b"alpha").hexdigest())}
    opener = Counter({"a.zip": b"other"})
    with pytest.raises(ChecksumError):
        fetch(tmp_path, files=files, opener=opener)
    assert list((tmp_path / "raw").iterdir()) == []


def test_fetch_only_the_named_archives(tmp_path):
    payloads = {"a.zip": b"alpha", "b.zip": b"beta"}
    opener = Counter(payloads)
    paths = fetch(tmp_path, names=["b.zip"], files=make_files(payloads), opener=opener)
    assert [p.name for p in paths] == ["b.zip"]
    assert len(opener.urls) == 1
