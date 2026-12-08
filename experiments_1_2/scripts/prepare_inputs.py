"""Rebuild the paired experimental inputs from the two original handoff ZIP files."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = {(0, "begin")} | {
    (count, position)
    for count in (2, 4, 6)
    for position in ("begin", "middle", "end")
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_lines(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_handoff(archive, name):
    prefix = f"{name}_handoff/"
    sums = json.loads(archive.read(prefix + "SHA256SUMS.json"))
    mismatches = []
    for filename, expected in sums.items():
        if digest(archive.read(prefix + filename)) != expected:
            mismatches.append(filename)
    # The original member 1 package and member 2 verification record both
    # document a README-only discrepancy. Experimental data must match.
    allowed = {"README_交接说明.md"} if name == "member1" else set()
    require(set(mismatches) <= allowed, f"{name} checksum mismatches: {mismatches}")
    return (lambda filename: archive.read(prefix + filename)), {
        "listed_files": len(sums), "mismatches": mismatches
    }


def model_records(catalogs, variants):
    records = []
    for variant in variants:
        qid = variant["question_id"]
        catalog = catalogs[qid]
        paragraphs = {p["paragraph_id"]: p for p in catalog["paragraphs"]}
        ids = variant["paragraph_ids"]
        count = variant["noise_count"]
        position = variant["position"]
        require((count, position) in CONDITIONS, f"Invalid condition for {qid}")
        require(len(ids) == len(set(ids)) == count + 2, f"Invalid paragraphs for {qid}")
        require(variant["variant_id"] == f"{qid}__d{count}__{position}", f"ID error: {qid}")
        selected = [paragraphs[pid] for pid in ids]
        require(all(set(p) == {"paragraph_id", "title", "text"} for p in selected),
                f"Unexpected paragraph fields for {qid}")
        records.append({"variant_id": variant["variant_id"], "question_id": qid,
                        "question": catalog["question"], "noise_count": count,
                        "position": position, "paragraphs": selected})
    return records


def prepare_split(first, second, split, n_questions, outputs):
    study = f"study_{split}"
    ids = json.loads(first(f"data/splits/{study}_ids.json"))
    catalogs = {r["question_id"]: r for r in json_lines(first(f"data/catalog/{study}.jsonl"))}
    variants = json_lines(first(f"data/variants/{study}.jsonl"))
    records = model_records(catalogs, variants)
    require(len(ids) == len(set(ids)) == n_questions and set(ids) == set(catalogs),
            f"{study}: invalid question inventory")
    counts = Counter((r["noise_count"], r["position"]) for r in records)
    require(counts == {key: n_questions for key in CONDITIONS}, f"{study}: condition counts")
    require(len({r["variant_id"] for r in records}) == len(records), f"{study}: duplicate IDs")
    for n in (0, 2, 4, 6):
        expected = json_lines(first(f"data/model/{study}_d{n}.jsonl"))
        actual = [r for r in records if (r["noise_count"], r["position"]) == (n, "begin")]
        require(actual == expected, f"{study} d{n}: mismatch with original model input")
    outputs[f"inputs/{study}.jsonl"] = "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records
    ).encode("utf-8")

    # Gold is read only after assembling prompt inputs, to audit permutations
    # and to export a separate evaluation file.
    gold_data = first(f"data/gold/{study}.jsonl")
    require(gold_data == second(f"data/gold/{study}.jsonl"), f"{study}: gold sources differ")
    gold = {r["question_id"]: r for r in json_lines(gold_data)}
    require(set(gold) == set(ids), f"{study}: missing gold")
    for r in records:
        g = gold[r["question_id"]]
        n = r["noise_count"]
        noise = g["noise_paragraph_ids"][:n]
        j = {"begin": 0, "middle": n // 2, "end": n}[r["position"]]
        order = noise[:j] + g["evidence_paragraph_ids"] + noise[j:]
        require(order == [p["paragraph_id"] for p in r["paragraphs"]], r["variant_id"])
    outputs[f"inputs/gold_{split}.jsonl"] = gold_data
    run = "dev_final" if split == "dev" else "test_d0"
    predictions = second(f"results/{run}/scored_predictions.jsonl")
    baseline = json_lines(predictions)
    require(len(baseline) == n_questions and {r["question_id"] for r in baseline} == set(ids),
            f"{study}: baseline questions differ")
    for r in baseline:
        g = gold[r["question_id"]]
        require(r["status"] == "ok" and r["noise_count"] == 0
                and r["final_paragraph_ids"] == g["evidence_paragraph_ids"]
                and r["reference_answer"] == g["answer"], f"Baseline mismatch: {r['question_id']}")
    outputs[f"inputs/member2_{split}_d0.jsonl"] = predictions
    return {
        "questions": len(ids),
        "variants": len(records),
        "baseline_em": sum(r["em"] for r in baseline) / len(baseline),
        "baseline_f1": sum(r["f1"] for r in baseline) / len(baseline),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member1", required=True, type=Path)
    parser.add_argument("--member2", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=ROOT, help="handoff directory")
    args = parser.parse_args()
    outputs = {}
    with ZipFile(args.member1) as z1, ZipFile(args.member2) as z2:
        first, member1_audit = read_handoff(z1, "member1")
        second, member2_audit = read_handoff(z2, "member2")
        manifest = json.loads(first("manifest.json"))
        for path, sha in manifest["data_sha256"].items():
            require(digest(first(path)) == sha, f"Member 1 data manifest mismatch: {path}")
        audit = {
            "member1_package": member1_audit,
            "member2_package": member2_audit,
            "dataset_version": manifest["dataset_version"],
            "member1_manifest_sha256": digest(first("manifest.json")),
            "member1_data_file_hashes_verified": len(manifest["data_sha256"]),
            "splits": {s: prepare_split(first, second, s, n, outputs)
                       for s, n in (("dev", 50), ("test", 200))},
        }
        outputs.update({
            "inputs/member2_frozen.json": second("configs/frozen.json"),
            "vendor/baseline_core.py": second("baseline/core.py"),
            "licenses/HotpotQA_SOURCE_AND_LICENSE.md": first("docs/SOURCES_AND_LICENSE.md"),
            "licenses/member2_CODE_LICENSE.txt": second("LICENSE_CODE.txt"),
            "licenses/Qwen_APACHE_LICENSE.txt": second("licenses/Qwen_APACHE_LICENSE.txt"),
            "licenses/llama_cpp_MIT_LICENSE.txt": second("licenses/llama_cpp_MIT_LICENSE.txt"),
            "licenses/model_sources.json": second("licenses/sources.json"),
            "inputs/member2_asset_manifest.json": second("asset_manifest.json"),
        })
    audit["output_sha256"] = {p: digest(content) for p, content in outputs.items()}
    outputs["inputs/source_verification.json"] = (
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")
    for name, content in outputs.items():
        target = args.out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    print(json.dumps(audit["splits"], indent=2))


if __name__ == "__main__":
    main()
