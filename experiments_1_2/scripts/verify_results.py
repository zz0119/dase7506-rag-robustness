"""Independently match each dataset variant, model response and offline score."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
import baseline_core as base


def require(check, message):
    if not check:
        raise ValueError(message)


def by_id(path, field):
    rows = base.read_jsonl(path)
    indexed = {r[field]: r for r in rows}
    require(len(indexed) == len(rows), f"Duplicate {field}: {path.name}")
    return indexed


def verify(phase):
    results = ROOT / "results"
    manifest_file = "run_manifest.json" if phase == "test" else "dev_manifest.json"
    manifest = json.loads((results / manifest_file).read_text(encoding="utf8"))
    config = json.loads((ROOT / "inputs/member2_frozen.json").read_text(encoding="utf8"))["config"]
    raw = by_id(results / f"raw_{phase}.jsonl", "variant_id")
    scored_path = results / f"study_{phase}.jsonl"
    scored = by_id(scored_path, "variant_id")
    source_path = ROOT / "inputs" / f"study_{phase}.jsonl"
    inputs = by_id(source_path, "variant_id")
    gold = by_id(ROOT / "inputs" / f"gold_{phase}.jsonl", "question_id")
    require(base.file_hash(source_path) == manifest["input_file_sha256"], "Source digest")
    require(base.file_hash(scored_path) == manifest["scored_sha256"], "Scored digest")
    successful = sum(r["status"] == "ok" for r in raw.values())
    require(raw.keys() == scored.keys() and len(raw) == manifest.get("completed", manifest["successful"]) == manifest["expected"], "Coverage")
    require(successful == manifest["successful"], "Successful response count")
    require(raw.keys() == inputs.keys() if phase == "test" else raw.keys() <= inputs.keys(), "Variant inventory")
    fingerprints = set()
    if phase == "test":
        require(len(raw) == 2000 and len(gold) == 200, "Formal design size")
    for key, rec in raw.items():
        inp, out = inputs[key], scored[key]
        fact = gold[inp["question_id"]]
        response = rec["response"]
        fingerprints.add(response.get("system_fingerprint"))
        choice = response["choices"][0]
        pids = [p["paragraph_id"] for p in inp["paragraphs"]]
        require(rec["request_hash"] == base.object_hash(base.request_payload(inp, config)), key + " prompt")
        require(rec["config_id"] == out["config_id"] == manifest["config_id"], key + " config")
        require(rec["question_id"] == out["question_id"] == inp["question_id"], key + " question")
        require(rec["position"] == inp["position"] == out["position"] and
                rec["noise_count"] == inp["noise_count"] == out["noise_count"], key + " condition")
        require(rec["paragraph_ids"] == out["paragraph_ids"] == pids, key + " order")
        require(out["complete_support_retained"] and set(fact["evidence_paragraph_ids"]) <= set(pids), key + " evidence")
        require(rec["status"] == out["status"] and choice["finish_reason"] == out["finish_reason"], key + " completion")
        require((rec["status"] == "ok" and choice["finish_reason"] == "stop") or
                (rec["status"] == "error" and choice["finish_reason"] == "length" and
                 rec["error"] == out["error"] == "output_limit"), key + " output status")
        require(choice["message"]["content"].strip() == rec["answer_text"] == out["answer_text"], key + " answer")
        require(response["usage"]["prompt_tokens"] == rec["input_tokens"] == out["input_tokens"] and
                response["usage"]["completion_tokens"] == rec["output_tokens"] == out["output_tokens"], key + " usage")
        require(rec["input_tokens"] == rec["preflight_prompt_tokens"], key + " full prompt consumed")
        require(response["model"] == config["model"] and
                (response.get("system_fingerprint") or "").startswith(manifest["design"]["server_identity"]["runtime_release"] + "-"),
                key + " runtime identity")
        require(not choice["message"].get("reasoning_content") and "<think>" not in rec["answer_text"] and
                not response.get("truncated") and response["timings"]["cache_n"] == 0 and
                response["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, key + " inference mode")
        require(rec["preflight_prompt_tokens"] + config["generation"]["max_tokens"] <= manifest["design"]["context_per_slot"],
                key + " prompt window")
        recalculated = base.answer_scores(rec["answer_text"], fact["answer"]) if rec["status"] == "ok" else {
            "em": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
        require(fact["answer"] == out["answer"] and all(out[k] == v for k, v in recalculated.items()), key + " score")
    require(len(fingerprints) == 1, "Mixed runtime builds")
    return {
        "questions": len({r["question_id"] for r in raw.values()}), "variants": len(raw),
        "successful": successful, "errors": len(raw)-successful,
        "config_id": manifest["config_id"], "max_input_tokens": max(r["input_tokens"] for r in raw.values()),
        "max_output_tokens": max(r["output_tokens"] for r in raw.values()),
        "max_abs_usage_minus_preflight": max(abs(r["input_tokens"] - r["preflight_prompt_tokens"]) for r in raw.values()),
        "system_fingerprint": next(iter(fingerprints)),
        "raw_sha256": base.file_hash(results / f"raw_{phase}.jsonl"), "scored_sha256": base.file_hash(scored_path),
    }


def main():
    source = json.loads((ROOT / "inputs/source_verification.json").read_text(encoding="utf8"))
    for name, digest in source["output_sha256"].items():
        require(base.file_hash(ROOT / name) == digest, name)
    audit = {phase: verify(phase) for phase in ("dev", "test")}
    require(audit["dev"]["config_id"] == audit["test"]["config_id"], "Phase configuration mismatch")
    base.write_json(ROOT / "results/validation.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
