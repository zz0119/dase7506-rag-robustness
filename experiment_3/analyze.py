"""Recompute metrics from raw responses and generate the handoff tables."""

import csv
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from methods import KS, NOISE
from run import ROOT, base, load_json, make_trials, score_rows

RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
METHODS = ("concat", "rank_all", "top_k")


def unique(rows, key):
    mapped = {row[key]: row for row in rows}
    if len(rows) != len(mapped):
        raise ValueError(f"Duplicate {key}")
    return mapped


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify(phase, k):
    out = RESULTS / phase
    manifest = load_json(out / "runtime_manifest.json")
    run_summary = load_json(out / "run_summary.json")
    frozen = load_json(ROOT / "configs/member2_frozen.json")["config"]
    variant_path = ROOT / f"inputs/study_{phase}.jsonl"
    gold_path = ROOT / f"inputs/gold_{phase}.jsonl"
    raw_path, scored_path = out / "raw.jsonl", out / "scored.jsonl"
    require(base.file_hash(raw_path) == run_summary["raw_sha256"], f"Raw digest {phase}")
    require(base.file_hash(scored_path) == run_summary["scored_sha256"], f"Scores digest {phase}")
    require(manifest["config_id"] == run_summary["config_id"] == base.object_hash(manifest["design"]),
            f"Runtime config {phase}")
    records = base.read_jsonl(variant_path)
    expected = {planned["trial_id"]: (planned, served) for planned, served in
                make_trials(records, KS if phase == "dev" else (k,))}
    raw = unique(base.read_jsonl(raw_path), "trial_id")
    scores = unique(base.read_jsonl(scored_path), "trial_id")
    require(set(expected) == set(raw) == set(scores), f"Missing or unexpected trial {phase}")
    require(len(raw) == run_summary["n"] == manifest["expected"] == (600 if phase == "dev" else 1800),
            f"Trial count {phase}")
    direct_requests = {row["request_hash"]: row for row in raw.values() if not row["reused_from_trial_id"]}
    require(len(direct_requests) == manifest["unique_requests"] == run_summary["unique_requests"],
            f"Distinct request count {phase}")
    require(len(raw) - len(direct_requests) == run_summary["identical_prompt_reuses"],
            f"Exact-prompt reuse count {phase}")
    for tid, (planned, served) in expected.items():
        row = raw[tid]
        require(all(row[name] == value for name, value in planned.items() if name != "preprocess_ms"), tid + " treatment")
        payload = base.request_payload(served, frozen)
        require(row["request_hash"] == base.object_hash(payload), tid + " request")
        require(row["config_id"] == manifest["config_id"], tid + " config")
        origin = direct_requests[row["request_hash"]]
        if row["reused_from_trial_id"]:
            require(origin["trial_id"] == row["reused_from_trial_id"] and origin["response"] == row["response"]
                    and row["elapsed_seconds"] is None, tid + " identical-prompt reuse")
        else:
            require(origin["trial_id"] == tid and row["elapsed_seconds"] is not None, tid + " real inference")
        response = row["response"]
        choice = response["choices"][0]
        message = choice["message"]
        usage = response["usage"]
        signature = response["system_fingerprint"]
        require(signature.startswith(manifest["design"]["runtime"]["llama_cpp_release"] + "-"), tid + " backend")
        require(response["model"] == frozen["model"] and not response.get("truncated")
                and not message.get("reasoning_content") and not usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
                tid + " generation")
        require((message.get("content") or "").strip() == row["answer_text"], tid + " answer")
        require(row["finish_reason"] == choice["finish_reason"]
                and ((row["status"], row["error"], row["finish_reason"]) in
                     {("ok", None, "stop"), ("error", "output_limit", "length")}), tid + " status")
        require(row["input_tokens"] == row["preflight_prompt_tokens"] == usage["prompt_tokens"]
                and row["output_tokens"] == usage["completion_tokens"]
                and row["input_tokens"] + frozen["generation"]["max_tokens"] <= manifest["design"]["runtime"]["context_per_slot"],
                tid + " token count")
        if row["error"] == "output_limit":
            require(row["output_tokens"] == frozen["generation"]["max_tokens"], tid + " output limit")
    for recalculated in score_rows(raw.values(), gold_path):
        require(recalculated == scores[recalculated["trial_id"]], recalculated["trial_id"] + " offline scoring")
    result = list(scores.values())
    require(sum(row["status"] != "ok" for row in result) == run_summary["errors"], f"Failure totals {phase}")
    return result


def metric(rows, noise, method, k):
    return {
        "noise": noise, "method": method, "k": k, "n": len(rows),
        "em_pct": 100 * mean(row["em"] for row in rows),
        "f1_pct": 100 * mean(row["f1"] for row in rows),
        "complete_support_pct": 100 * mean(row["complete_support_retained"] for row in rows),
        "mean_input_tokens": mean(row["input_tokens"] for row in rows),
        "mean_output_tokens": mean(row["output_tokens"] for row in rows),
        "mean_total_tokens": mean(row["input_tokens"] + row["output_tokens"] for row in rows),
        "errors": sum(row["status"] != "ok" for row in rows),
    }


def summaries(rows):
    groups = defaultdict(list)
    for row in rows:
        method, k = row["method"], row["k"]
        groups[(row["noise_count"], method, k)].append(row)
        groups[("all", method, k)].append(row)
    return [metric(groups[(noise, method, k)], noise, method, k)
            for noise in (*NOISE, "all") for method in METHODS
            for k in sorted({key[2] for key in groups if key[:2] == (noise, method)})]


def percentile(sorted_values, fraction):
    return sorted_values[round(fraction * (len(sorted_values) - 1))]


def contrasts(rows):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["variant_id"]][row["method"]] = row
    output = []
    for noise in (*NOISE, "all"):
        for method in METHODS[1:]:
            deltas = defaultdict(list)
            for paired in grouped.values():
                direct, target = paired["concat"], paired[method]
                if noise == "all" or direct["noise_count"] == noise:
                    deltas[direct["question_id"]].append((target["em"] - direct["em"], target["f1"] - direct["f1"]))
            em = [mean(pair[0] for pair in values) for _, values in sorted(deltas.items())]
            f1 = [mean(pair[1] for pair in values) for _, values in sorted(deltas.items())]
            rng = random.Random(20261205)
            boot_em, boot_f1 = [], []
            for _ in range(2000):
                indices = rng.choices(range(len(em)), k=len(em))
                boot_em.append(100 * mean(em[i] for i in indices))
                boot_f1.append(100 * mean(f1[i] for i in indices))
            boot_em.sort()
            boot_f1.sort()
            output.append({
                "noise": noise, "method": method, "n_questions": len(em),
                "em_delta_pp": 100 * mean(em),
                "em_ci_low_pp": percentile(boot_em, .025), "em_ci_high_pp": percentile(boot_em, .975),
                "f1_delta_pp": 100 * mean(f1),
                "f1_ci_low_pp": percentile(boot_f1, .025), "f1_ci_high_pp": percentile(boot_f1, .975),
            })
    return output


def cases(rows):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["variant_id"]][row["method"]] = row
    example_types = (
        ("rank_improves_em", lambda direct, rank, top: direct["f1"] == 0 and rank["em"] == 1),
        ("top_k_improves_em", lambda direct, rank, top: direct["f1"] == 0 and top["em"] == 1),
        ("top_k_drops_support_and_loses_em",
         lambda direct, rank, top: direct["em"] == 1 and top["f1"] == 0 and not top["complete_support_retained"]),
    )
    examples = []
    questions = unique(base.read_jsonl(ROOT / "inputs/study_test.jsonl"), "variant_id")
    for name, matches in example_types:
        example = next((p for _, p in sorted(grouped.items())
                        # Member 3 documented the Jumpship/Playdead source mismatch for this question.
                        if p["concat"]["question_id"] != "5a7280105542994cef4bc2e4"
                        and matches(p["concat"], p["rank_all"], p["top_k"])
                        and all(r["status"] == "ok" for r in p.values())), None)
        if not example:
            continue
        direct = example["concat"]
        question = questions[direct["variant_id"]]
        examples.append({
            "case": name, "question_id": direct["question_id"], "variant_id": direct["variant_id"],
            "question": question["question"], "noise_count": direct["noise_count"],
            "gold_answer": direct["gold_answer"], "evidence_paragraph_ids": direct["evidence_paragraph_ids"],
            "candidate_titles": {p["paragraph_id"]: p["title"] for p in question["paragraphs"]},
            "methods": {m: {key: r[key] for key in ("answer_text", "final_paragraph_ids", "input_tokens",
                                                   "em", "f1", "complete_support_retained")}
                        for m, r in sorted(example.items())},
        })
    return examples


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    decision = load_json(RESULTS / "dev/k_selection.json")
    k = decision["k"]
    dev = verify("dev", k)
    test = verify("test", k)
    dev_run, test_run = [load_json(RESULTS / phase / "runtime_manifest.json") for phase in ("dev", "test")]
    require(dev_run["config_id"] == test_run["config_id"] == decision["config_id"], "Dev or test configuration changed")
    require(base.file_hash(RESULTS / "dev/scored.jsonl") == decision["dev_scored_sha256"], "Dev selection source changed")
    require(test_run["test_k"] == k, "Test k differs from frozen dev decision")
    dev_summary_record = load_json(RESULTS / "dev/run_summary.json")
    test_summary_record = load_json(RESULTS / "test/run_summary.json")
    expected_k = min(KS, key=lambda n: (-decision["options"][str(n)]["f1"],
                                       decision["options"][str(n)]["mean_total_tokens"], n))
    require(k == expected_k, "Dev selection rule mismatch")
    dev_summary, test_summary = summaries(dev), summaries(test)
    for option in KS:
        column = next(row for row in dev_summary if row["noise"] == "all"
                      and row["method"] == "top_k" and row["k"] == option)
        recorded = decision["options"][str(option)]
        require(column["f1_pct"] == 100 * recorded["f1"]
                and column["mean_total_tokens"] == recorded["mean_total_tokens"], "Dev decision metrics mismatch")
    for group in test_summary:
        require(group["n"] == (600 if group["noise"] == "all" else 200), "Test group has wrong denominator")
        if group["method"] in {"concat", "rank_all"}:
            require(group["complete_support_pct"] == 100, "Whole-context method lost evidence")
    REPORTS.mkdir(exist_ok=True)
    write_csv(REPORTS / "dev_summary.csv", dev_summary)
    write_csv(REPORTS / "condition_summary.csv", test_summary)
    write_csv(REPORTS / "paired_contrasts.csv", contrasts(test))
    base.write_json(REPORTS / "qualitative_cases.json", cases(test))
    base.write_json(RESULTS / "validation.json", {
        "status": "PASS", "development_n": len(dev), "test_n": len(test), "frozen_k": k,
        "config_id": decision["config_id"], "development_errors": sum(r["status"] != "ok" for r in dev),
        "test_errors": sum(r["status"] != "ok" for r in test), "test_inputs_per_condition": 200,
        "development_unique_requests": dev_summary_record["unique_requests"],
        "test_unique_requests": test_summary_record["unique_requests"],
        "test_exact_prompt_reuses": test_summary_record["identical_prompt_reuses"],
        "checks": ["paired coverage", "input order", "prompt hash", "frozen configuration", "inference status",
                   "actual usage", "exact prompt reuse", "EM/F1 recomputation", "complete support", "dev selection"],
    })
    print(f"Verified {len(dev)} development and {len(test)} test trials, k={k}.")


if __name__ == "__main__":
    main()
