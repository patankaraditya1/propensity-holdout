"""Download, verify, extract and load the Lazada voucher dataset."""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, expected_md5: str, log) -> None:
    """Download url to dest unless a file with the expected checksum exists."""
    if dest.exists() and md5sum(dest) == expected_md5:
        log.info("Archive already present with correct checksum: %s", dest.name)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("Downloading %s", url.split("?")[0])
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as out:
        while block := r.read(1 << 20):
            out.write(block)
    got = md5sum(tmp)
    if got != expected_md5:
        tmp.unlink()
        raise ValueError(f"Checksum mismatch for {dest.name}: expected {expected_md5}, got {got}")
    tmp.rename(dest)
    log.info("Downloaded and verified %s", dest.name)


def safe_extract(zip_path: Path, out_dir: Path, wanted: set[str], log) -> None:
    """Extract only the named members, refusing any path that escapes out_dir."""
    out_dir = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if Path(name).name not in wanted or name.startswith("__MACOSX"):
                continue
            target = (out_dir / name).resolve()
            if out_dir not in target.parents:
                raise ValueError(f"Unsafe path in archive: {name}")
            z.extract(name, out_dir)
            log.info("Extracted %s", name)


def raw_csv_path(cfg: dict, split: str) -> Path:
    return cfg["abs_paths"]["raw_dir"] / cfg["dataset"]["inner_dir"] / cfg["dataset"]["files"][split]["name"]


def feature_columns(cfg: dict) -> list[str]:
    return [f"f{i}" for i in range(cfg["dataset"]["n_features"])]


def load_raw(cfg: dict, split: str) -> pd.DataFrame:
    return pd.read_csv(raw_csv_path(cfg, split))
