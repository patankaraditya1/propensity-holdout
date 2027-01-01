"""Step 1: download the Lazada dataset, verify checksums, extract the CSVs."""
from holdout.config import get_logger, load_config
from holdout.data import download, md5sum, raw_csv_path, safe_extract

log = get_logger("01_download")


def main() -> None:
    cfg = load_config()
    ds = cfg["dataset"]
    zip_path = cfg["abs_paths"]["data_dir"] / ds["zip_name"]
    download(ds["zip_url"], zip_path, ds["zip_md5"], log)

    wanted = {f["name"] for f in ds["files"].values()} | {"LICENSE"}
    safe_extract(zip_path, cfg["abs_paths"]["raw_dir"], wanted, log)

    for split, spec in ds["files"].items():
        path = raw_csv_path(cfg, split)
        got = md5sum(path)
        if got != spec["md5"]:
            raise SystemExit(f"FAIL: {path.name} checksum {got} != expected {spec['md5']}")
        log.info("OK %s (%s) md5 verified", split, path.name)


if __name__ == "__main__":
    main()
