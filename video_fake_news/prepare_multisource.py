"""Build a reproducible manifest from the three downloaded evaluation datasets."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tempfile
import zipfile
from urllib.parse import quote


def download(url: str, target: Path) -> None:
    if target.exists():
        return
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".pending", delete=False) as handle:
        pending = Path(handle.name)
    try:
        subprocess.run(["curl.exe", "--fail", "--silent", "--show-error", "--location",
                        "--max-time", "45", "--retry", "2", "--output", str(pending), url], check=True)
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.gettempdir())
    rng = random.Random(90217)
    rows = []
    reports = Path(r"C:\Users\Shikhar\.codex\visualizations\2026\12\08\01a255f0-8077-7e30-a6ef-3352b7a1c383")
    old_realorfake = json.loads((reports / "realorfake_results.json").read_text(encoding="utf-8"))
    known_realorfake = {r["video_id"].rstrip("0123456789_") for r in old_realorfake["clips"]}
    comgen = temp / "political-lens-comgenvid"
    used = set()
    for name in ("planned.jsonl", "fresh_planned.jsonl"):
        for line in (comgen / name).read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            path = comgen / entry["path"]
            if path.exists() and str(path) not in used:
                used.add(str(path))
                rows.append(dict(path=str(path), dataset="ComGenVid", source=entry["source"],
                                 group=entry["group"], label=entry["label"], previously_seen=True))

    comgen_groups = {(r["source"], r["group"]) for r in rows}
    fresh_comgen = []
    by_source = defaultdict(dict)
    for line in (comgen / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        source = entry["source_model"].lower()
        group = entry["filename"][:11] if source == "msvd" else entry["filename"]
        if (source, group) not in comgen_groups:
            by_source[source].setdefault(group, entry)
    for source, count in (("msvd", 40), ("sora", 20), ("veo3", 20)):
        for group, entry in rng.sample(sorted(by_source[source].items()), count):
            fresh_comgen.append((source, group, entry))

    def fetch_comgen(item):
        source, group, entry = item
        target = args.output / ("comgen_" + hashlib.sha256(entry["file_name"].encode()).hexdigest()[:20] + ".mp4")
        if not target.exists():
            download(
                "https://huggingface.co/datasets/OmerXYZ/comgenvid/resolve/17f9ab6c548d9a30f5b22c09e17daee74536b653/"
                + quote(entry["file_name"]) + "?download=true", target)
        return dict(path=str(target.resolve()), dataset="ComGenVid", source=source,
                    group=group, label=int(source != "msvd"), previously_seen=False, fresh_test=True)

    with ThreadPoolExecutor(max_workers=16) as pool:
        rows.extend(pool.map(fetch_comgen, fresh_comgen))

    realorfake = temp / "political-lens-realorfake-7211967"
    with zipfile.ZipFile(realorfake / "videos.zip") as archive:
        for line in (realorfake / "test.jsonl").read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            filename = hashlib.sha256(entry["video"].encode()).hexdigest()[:20] + ".mp4"
            target = args.output / filename
            if not target.exists():
                target.write_bytes(archive.read(entry["video"]))
            # Numbered variants of the same scene stay together.
            group = entry["video_id"].rstrip("0123456789_")
            rows.append(dict(path=str(target.resolve()), dataset="RealOrFake", source=entry["source"],
                             group=group, label=int(entry["label"] == "fake"), previously_seen=group in known_realorfake))

    civic = temp / "political-lens-civicbench"
    info = json.loads((civic / "info.json").read_text(encoding="utf-8"))
    paths = [entry["rfilename"] for entry in info["siblings"]]
    known_civic_paths = json.loads((civic / "selection.json").read_text(encoding="utf-8"))["paths"]
    known_civic = {Path(p).stem if "/generated/" in p else Path(p).stem.rsplit("_", 1)[0] for p in known_civic_paths}
    real_groups, fake_groups = defaultdict(list), defaultdict(list)
    excluded = {"wc107445233", "wc71000095"}
    for path in sorted(paths):
        stem = Path(path).stem
        if path.startswith("videos/real/") and stem.rsplit("_", 1)[0] not in excluded:
            real_groups[stem.rsplit("_", 1)[0]].append(path)
        if path.startswith("videos/generated/"):
            fake_groups[path.split("/")[2]].append(path)
    selected = [rng.choice(real_groups[key]) for key in rng.sample(sorted(real_groups), 160)]
    for generator in sorted(fake_groups):
        # Hunyuan clips are evaluation-only under this release's terms.
        selected.extend(rng.sample(fake_groups[generator], 23 if generator != "hunyuan15" else 20))

    def fetch(path):
        target = civic / (hashlib.sha256(path.encode()).hexdigest()[:16] + ".mp4")
        if not target.exists():
            download(
                f"https://huggingface.co/datasets/kurbanintelligencelab/CivicBench/resolve/{info['sha']}/{path}?download=true",
                target)
        is_fake = "/generated/" in path
        stem = Path(path).stem
        return dict(path=str(target), dataset="CivicBench", source=path.split("/")[2] if is_fake else "real",
                    group=stem if is_fake else stem.rsplit("_", 1)[0], label=int(is_fake),
                    evaluation_only="/hunyuan15/" in path,
                    previously_seen=(stem if is_fake else stem.rsplit("_", 1)[0]) in known_civic)

    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = {pool.submit(fetch, path): path for path in selected}
        for index, future in enumerate(as_completed(futures), 1):
            try:
                rows.append(future.result())
            except subprocess.CalledProcessError as error:
                raise RuntimeError(f"Download failed for {futures[future]}. Rerun to resume.") from error
            if index % 40 == 0:
                print(f"Prepared {index}/{len(selected)} CivicBench clips", flush=True)

    seen_groups = {(row["dataset"], row["group"]) for row in rows if row["previously_seen"]}
    # Stable hashing keeps paired real/fake scenes, source videos, and generator variants together.
    for row in rows:
        key = row["dataset"] + "/" + row["group"]
        bucket = int(hashlib.sha256(("90217/" + key).encode()).hexdigest()[:8], 16) % 100
        row["split"] = "test" if bucket < 20 else "validation" if bucket < 35 else "train"
        if row.get("evaluation_only"):
            row["split"] = "external_test"
        if row.get("fresh_test"):
            row["split"] = "test"
        if (row["dataset"], row["group"]) in seen_groups and row["split"] == "test":
            row["split"] = "validation"
    manifest = args.output / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"Wrote {len(rows)} records to {manifest}", flush=True)


if __name__ == "__main__":
    main()
