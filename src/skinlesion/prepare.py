"""Download HAM10000 from Harvard Dataverse, extract it, and write lesion-level splits.

Source: Tschandl, P., Rosendahl, C. & Kittler, H. "The HAM10000 dataset, a large
collection of multi-source dermatoscopic images of common pigmented skin
lesions." Sci. Data 5, 180161 (2018). https://doi.org/10.1038/sdata.2018.161
Data: Harvard Dataverse, https://doi.org/10.7910/DVN/DBW86T
Licence: CC BY-NC 4.0 (non-commercial, attribution required). This repository
does not redistribute any images; this script fetches them from the official
source onto your machine. By running it you accept the dataset's licence.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from skinlesion.data import (
    assert_no_lesion_leakage,
    load_metadata,
    make_smoke_dataset,
    split_by_lesion,
)

DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile"
# Dataverse file ids and MD5s for doi:10.7910/DVN/DBW86T (checked 2026-12).
ARCHIVES = {
    "HAM10000_images_part_1.zip": (3172585, "4639bfa73ab251610530a97c898e6e46"),
    "HAM10000_images_part_2.zip": (3172584, "da43d6cc50f6613013be07e8986b384b"),
}
METADATA = ("HAM10000_metadata.csv", 4338392)  # fetched with ?format=original
IMAGE_RE = re.compile(r"^ISIC_\d{7}\.jpg$")
EXPECTED_IMAGES = 10015


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "skinlesion-prepare"})
    with urllib.request.urlopen(req) as r, tmp.open("wb") as f:
        total = int(r.headers.get("Content-Length") or 0) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            while block := r.read(1 << 20):
                f.write(block)
                bar.update(len(block))
    tmp.replace(dest)


def fetch_all(download_dir: Path) -> None:
    download_dir.mkdir(parents=True, exist_ok=True)
    meta_name, meta_id = METADATA
    if not (download_dir / meta_name).exists():
        download(f"{DATAVERSE}/{meta_id}?format=original", download_dir / meta_name)
    for name, (file_id, md5) in ARCHIVES.items():
        dest = download_dir / name
        if dest.exists() and md5sum(dest) == md5:
            print(f"{name}: present, checksum OK")
            continue
        download(f"{DATAVERSE}/{file_id}", dest)
        if (got := md5sum(dest)) != md5:
            raise SystemExit(f"{name}: MD5 mismatch (got {got}, expected {md5})")


def extract_images(download_dir: Path, image_dir: Path, resize: int) -> int:
    """Extract ISIC_*.jpg files (flattened), optionally resizing the short side."""
    image_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for name in ARCHIVES:
        with zipfile.ZipFile(download_dir / name) as zf:
            members = [m for m in zf.infolist() if IMAGE_RE.match(Path(m.filename).name)]
            for m in tqdm(members, desc=f"extract {name}"):
                # Only the validated basename is used, so archive paths cannot escape.
                out = image_dir / Path(m.filename).name
                n += 1
                if out.exists():
                    continue
                with zf.open(m) as src:
                    if resize > 0:
                        with Image.open(src) as im:
                            im = im.convert("RGB")
                            scale = resize / min(im.size)
                            if scale < 1:
                                size = (round(im.width * scale), round(im.height * scale))
                                im = im.resize(size, Image.Resampling.LANCZOS)
                            im.save(out, quality=95)
                    else:
                        with out.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
    return n


def write_splits(meta_csv: Path, out_csv: Path, val: float, test: float, seed: int) -> None:
    df = split_by_lesion(load_metadata(meta_csv), val, test, seed)
    assert_no_lesion_leakage(df)
    df.to_csv(out_csv, index=False)
    summary = df.groupby(["split", "dx"]).size().unstack(fill_value=0)
    summary["total"] = summary.sum(axis=1)
    lesions = df.groupby("split")["lesion_id"].nunique().rename("lesions")
    print(summary.join(lesions).to_string())
    print(f"wrote {out_csv}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data-dir", type=Path, default=Path("data/ham10000"))
    p.add_argument(
        "--download-dir", type=Path, help="where archives live (default: DATA_DIR/downloads)"
    )
    p.add_argument("--skip-download", action="store_true", help="use archives already present")
    p.add_argument(
        "--resize",
        type=int,
        default=300,
        help="resize so the short side is at most this many px (0 = keep originals)",
    )
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="instead of downloading, generate a tiny synthetic dataset (for testing)",
    )
    args = p.parse_args(argv)

    if args.smoke:
        meta, image_dir = make_smoke_dataset(args.data_dir)
        write_splits(meta, args.data_dir / "splits.csv", args.val_frac, args.test_frac, args.seed)
        print(f"smoke images in {image_dir}")
        return

    download_dir = args.download_dir or args.data_dir / "downloads"
    if not args.skip_download:
        print(__doc__)
        fetch_all(download_dir)
    n = extract_images(download_dir, args.data_dir / "images", args.resize)
    if n != EXPECTED_IMAGES:
        print(f"warning: found {n} images, expected {EXPECTED_IMAGES}")
    write_splits(
        download_dir / METADATA[0],
        args.data_dir / "splits.csv",
        args.val_frac,
        args.test_frac,
        args.seed,
    )


if __name__ == "__main__":
    main()
