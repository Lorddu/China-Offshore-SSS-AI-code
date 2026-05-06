import argparse
import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(dataset_root):
    manifest_path = dataset_root / "metadata" / "image_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(str(manifest_path))
    return pd.read_csv(manifest_path)


def image_files(dataset_root):
    image_root = dataset_root / "images"
    if not image_root.exists():
        raise FileNotFoundError(str(image_root))
    return sorted(p for p in image_root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def verify_images(dataset_root):
    records = []
    for path in image_files(dataset_root):
        rel = path.relative_to(dataset_root).as_posix()
        ok = True
        width = None
        height = None
        message = ""
        try:
            with Image.open(path) as img:
                width, height = img.size
                img.verify()
        except Exception as exc:
            ok = False
            message = type(exc).__name__
        records.append(
            {
                "release_path": rel,
                "readable": ok,
                "width": width,
                "height": height,
                "sha256": sha256_file(path) if ok else "",
                "message": message,
            }
        )
    return pd.DataFrame(records)


def summarize_manifest(manifest):
    rows = []
    for columns in [
        ["region"],
        ["standard_label"],
        ["benchmark_label"],
        ["region", "standard_label"],
        ["region", "benchmark_label"],
    ]:
        if not all(c in manifest.columns for c in columns):
            continue
        summary = manifest.groupby(columns, dropna=False).size().reset_index(name="images")
        summary.insert(0, "summary_level", "+".join(columns))
        rows.append(summary)
    return pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame()


def summarize_split(dataset_root):
    split_path = dataset_root / "metadata" / "train_val_test_split.csv"
    if not split_path.exists():
        return pd.DataFrame()
    split = pd.read_csv(split_path)
    columns = [c for c in ["region", "benchmark_label", "split"] if c in split.columns]
    return split.groupby(columns, dropna=False).size().reset_index(name="images") if columns else pd.DataFrame()


def compare_manifest_to_files(manifest, verified):
    if "release_path" not in manifest.columns:
        return pd.DataFrame()
    manifest_paths = set(manifest["release_path"].dropna().astype(str))
    file_paths = set(verified["release_path"].astype(str))
    records = []
    for path in sorted(manifest_paths - file_paths):
        records.append({"release_path": path, "status": "listed_not_found"})
    for path in sorted(file_paths - manifest_paths):
        records.append({"release_path": path, "status": "found_not_listed"})
    return pd.DataFrame(records)


def run(dataset_root, output_dir):
    dataset_root = Path(dataset_root).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(dataset_root)
    verified = verify_images(dataset_root)
    manifest_summary = summarize_manifest(manifest)
    split_summary = summarize_split(dataset_root)
    path_check = compare_manifest_to_files(manifest, verified)
    verified.to_csv(output_dir / "image_readability_check.csv", index=False)
    manifest_summary.to_csv(output_dir / "manifest_summary.csv", index=False)
    split_summary.to_csv(output_dir / "split_summary_check.csv", index=False)
    path_check.to_csv(output_dir / "manifest_file_path_check.csv", index=False)
    overview = pd.DataFrame(
        [
            {"item": "manifest_records", "value": len(manifest)},
            {"item": "image_files", "value": len(verified)},
            {"item": "readable_images", "value": int(verified["readable"].sum())},
            {"item": "unreadable_images", "value": int((~verified["readable"]).sum())},
            {"item": "manifest_paths_not_found", "value": int((path_check["status"] == "listed_not_found").sum()) if not path_check.empty else 0},
            {"item": "files_not_listed_in_manifest", "value": int((path_check["status"] == "found_not_listed").sum()) if not path_check.empty else 0},
        ]
    )
    overview.to_csv(output_dir / "dataset_overview_check.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    run(args.dataset_root, args.output_dir)


if __name__ == "__main__":
    main()
