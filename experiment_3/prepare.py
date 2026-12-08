"""Verify the three source ZIPs and stage only the middle-position experiment data."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from methods import NOISE

ROOT = Path(__file__).resolve().parent
INPUT_KEYS = {"variant_id", "question_id", "question", "noise_count", "position", "paragraphs"}
PARAGRAPH_KEYS = {"paragraph_id", "title", "text"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def jsonl(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def encoded_rows(rows):
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode()


def index(rows, field):
    output = {row[field]: row for row in rows}
    if len(output) != len(rows):
        raise ValueError(f"Duplicate {field}")
    return output


def checked_archive(source, member):
    path = source / f"member{member}_handoff.zip"
    prefix = f"member{member}_handoff/"
    with ZipFile(path) as archive:
        sums = json.loads(archive.read(prefix + "SHA256SUMS.json"))
        files = {}
        for name, digest in sums.items():
            # The upstream README hash is stale. Data and code still require exact hashes.
            if member == 1 and name == "README_交接说明.md":
                continue
            data = archive.read(prefix + name)
            if sha(data) != digest:
                raise ValueError(f"Hash mismatch in {path.name}/{name}")
            files[name] = data
    return files


def checked_split(m1, m2, m3, split, count):
    study = f"study_{split}"
    gold_path = f"data/gold/{study}.jsonl"
    gold_data = m1[gold_path]
    if gold_data != m2[gold_path] or gold_data != m3[f"inputs/gold_{split}.jsonl"]:
        raise ValueError(f"Gold mismatch for {study}")
    ids = json.loads(m1[f"data/splits/{study}_ids.json"])
    gold = index(jsonl(gold_data), "question_id")
    catalog = index(jsonl(m1[f"data/catalog/{study}.jsonl"]), "question_id")
    variants = index(jsonl(m1[f"data/variants/{study}.jsonl"]), "variant_id")
    if len(ids) != count or len(set(ids)) != count or set(ids) != set(gold) or set(ids) != set(catalog):
        raise ValueError(f"Question roster mismatch for {study}")
    records = [row for row in jsonl(m3[f"inputs/{study}.jsonl"])
               if row["position"] == "middle" and row["noise_count"] in NOISE]
    expected = {(qid, noise) for qid in ids for noise in NOISE}
    if len(records) != len(expected) or {(r["question_id"], r["noise_count"]) for r in records} != expected:
        raise ValueError(f"Middle-position coverage mismatch for {study}")
    index(records, "variant_id")
    for row in records:
        qid = row["question_id"]
        reference = catalog[qid]
        variant = variants[row["variant_id"]]
        doc_ids = variant["paragraph_ids"]
        docs = index(reference["paragraphs"], "paragraph_id")
        if set(row) != INPUT_KEYS or any(set(para) != PARAGRAPH_KEYS for para in row["paragraphs"]):
            raise ValueError(f"Unexpected inference fields in {row['variant_id']}")
        if (any(row[field] != variant[field] for field in ("question_id", "noise_count", "position"))
                or row["question"] != reference["question"] or row["paragraphs"] != [docs[pid] for pid in doc_ids]
                or len(gold[qid]["evidence_paragraph_ids"]) != 2
                or not set(gold[qid]["evidence_paragraph_ids"]).issubset(doc_ids)
                or len(doc_ids) != 2 + row["noise_count"]):
            raise ValueError(f"Candidate or order mismatch in {row['variant_id']}")
    return records, gold_data, set(ids)


def prepare(source):
    m1, m2, m3 = [checked_archive(source, member) for member in (1, 2, 3)]
    dataset = json.loads(m1["manifest.json"])
    for name, digest in dataset["data_sha256"].items():
        if sha(m1[name]) != digest:
            raise ValueError(f"Member 1 manifest mismatch in {name}")
    for original, copy in (
        ("baseline/core.py", "vendor/baseline_core.py"),
        ("configs/frozen.json", "inputs/member2_frozen.json"),
        ("asset_manifest.json", "inputs/member2_asset_manifest.json"),
    ):
        if m2[original] != m3[copy]:
            raise ValueError(f"Member 2 and member 3 copies differ: {original}")
    files = {
        "vendor/baseline_core.py": m2["baseline/core.py"],
        "configs/member2_frozen.json": m2["configs/frozen.json"],
        "configs/member2_asset_manifest.json": m2["asset_manifest.json"],
        "configs/member3_run_manifest.json": m3["results/run_manifest.json"],
        "licenses/HotpotQA_SOURCE_AND_LICENSE.md": m1["docs/SOURCES_AND_LICENSE.md"],
        "licenses/member2_CODE_LICENSE.txt": m2["LICENSE_CODE.txt"],
        "licenses/llama_cpp_MIT_LICENSE.txt": m2["licenses/llama_cpp_MIT_LICENSE.txt"],
        "licenses/Qwen_APACHE_LICENSE.txt": m2["licenses/Qwen_APACHE_LICENSE.txt"],
    }
    rosters = []
    for split, count in (("dev", 50), ("test", 200)):
        rows, gold, roster = checked_split(m1, m2, m3, split, count)
        files[f"inputs/study_{split}.jsonl"] = encoded_rows(rows)
        files[f"inputs/gold_{split}.jsonl"] = gold
        rosters.append(roster)
    if rosters[0] & rosters[1]:
        raise ValueError("Dev and test overlap")
    manifest = {
        "dataset_version": dataset["dataset_version"],
        "source_zips": {f"member{i}_handoff.zip": sha((source / f"member{i}_handoff.zip").read_bytes())
                        for i in (1, 2, 3)},
        "inputs_sha256": {name: sha(data) for name, data in files.items()},
        "position": "middle", "noise_counts": list(NOISE), "dev_variants": 150, "test_variants": 600,
    }
    files["inputs/source_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    for name, data in files.items():
        path = ROOT / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Existing input differs: {path}")
    for name, data in files.items():
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print("Verified 150 development variants and 600 test variants across all three source archives.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    prepare(cli.parse_args().source)
