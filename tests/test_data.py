import logging
import zipfile

import pytest

from holdout.data import md5sum, safe_extract

LOG = logging.getLogger("test")


def test_md5sum(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes(b"hello")
    assert md5sum(p) == "5d41402abc4b2a76b9719d911017c592"


def test_safe_extract_blocks_path_traversal(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("../escape.csv", "x")
    with pytest.raises(ValueError):
        safe_extract(z, tmp_path / "out", {"escape.csv"}, LOG)
    assert not (tmp_path / "escape.csv").exists()


def test_safe_extract_skips_unwanted_and_macosx(tmp_path):
    z = tmp_path / "ok.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("d/keep.csv", "1")
        f.writestr("d/skip.csv", "2")
        f.writestr("__MACOSX/d/._keep.csv", "3")
    safe_extract(z, tmp_path / "out", {"keep.csv", "._keep.csv"}, LOG)
    assert (tmp_path / "out/d/keep.csv").exists()
    assert not (tmp_path / "out/d/skip.csv").exists()
    assert not (tmp_path / "out/__MACOSX").exists()
