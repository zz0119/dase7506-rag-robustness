"""Run paired Experiment 3 trials against the frozen local model."""

import argparse
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
from http.client import HTTPConnection
from pathlib import Path
from statistics import mean
from time import perf_counter, sleep

from methods import B, K1, KS, NOISE, treatments, trial_id

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parent / ".member4-assets"
PORT = 18768
WORKERS = 4
SLOT_CONTEXT = 4096
sys.path.insert(0, str(ROOT / "vendor"))
import baseline_core as base


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save_rows(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def rpc(path, payload=None):
    connection = HTTPConnection("127.0.0.1", PORT, timeout=600)
    try:
        if payload is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        content = response.read()
        if response.status != 200:
            raise RuntimeError(f"{path}: HTTP {response.status}: {content[:400]!r}")
        return json.loads(content)
    finally:
        connection.close()


@contextmanager
def server(args, runtime, out):
    argv = [
        str(args.server), "-m", str(args.model), "--alias", runtime["model"],
        "--host", "127.0.0.1", "--port", str(PORT),
        "-c", str(SLOT_CONTEXT * WORKERS), "-t", "4", "-tb", "4",
        "-ngl", "0" if args.cpu else "all", "--parallel", str(WORKERS),
        "--jinja", "--chat-template-kwargs", '{"enable_thinking":false}',
        "--reasoning-budget", "0", "--no-context-shift", "--no-cache-prompt", "--no-warmup",
    ]
    argv.extend(["--device", "none" if args.cpu else "CUDA0"])
    with (out / "server.log").open("ab") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited. See {out / 'server.log'}")
                try:
                    if rpc("/health").get("status") == "ok":
                        break
                except (OSError, RuntimeError):
                    sleep(1)
            else:
                raise RuntimeError(f"llama-server was not ready after 120 seconds. See {out / 'server.log'}")
            props = rpc("/props")
            slots = props["default_generation_settings"]["n_ctx"]
            if slots != SLOT_CONTEXT or props["total_slots"] != WORKERS:
                raise ValueError(f"Unexpected slot configuration: {slots} tokens, {props['total_slots']} slots")
            if [row["id"] for row in rpc("/v1/models")["data"]] != [runtime["model"]]:
                raise ValueError("Server model alias differs from the frozen model")
            runtime["chat_template_sha256"] = base.object_hash(props["chat_template"])
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def runtime_identity(args, frozen):
    config = frozen["config"]
    model_hash = base.file_hash(args.model)
    if model_hash != config["model_sha256"]:
        raise ValueError("GGUF differs from the Member 2 frozen model")
    version = subprocess.run([str(args.server), "--version"], capture_output=True,
                             text=True, check=True)
    version_text = (version.stdout + "\n" + version.stderr).strip()
    release = config["runtime"]["release"]
    if f"build {release.removeprefix('b')}," not in version_text:
        raise ValueError(f"Use llama.cpp {release}. Found: {version_text[-250:]}")
    if frozen["system_prompt"] != base.SYSTEM or frozen["scoring_version"] != base.SCORING_VERSION:
        raise ValueError("Member 2 prompt or scoring implementation mismatch")
    devices = subprocess.run([str(args.server), "--list-devices"], capture_output=True,
                             text=True, check=True)
    device_text = devices.stdout + "\n" + devices.stderr
    device = next((line.strip().split(" (")[0] for line in device_text.splitlines()
                   if "CUDA0:" in line and "V100" in line), None)
    if not args.cpu and (sys.platform != "linux" or device is None):
        raise RuntimeError("The Linux V100 must appear as CUDA0 in llama-server --list-devices")
    return {
        "gpu_device": device if not args.cpu else None,
        "model": config["model"], "model_sha256": model_hash, "model_revision": config["model_revision"],
        "member2_config_id": frozen["config_id"], "llama_cpp_release": release,
        "llama_server_sha256": base.file_hash(args.server),
        "server_build": next(line for line in version_text.splitlines() if "version:" in line),
        "platform": platform.platform(), "cores": os.cpu_count(),
        "backend": "CPU" if args.cpu else "CUDA",
        "workers": WORKERS, "context_per_slot": SLOT_CONTEXT, "cpu_threads": 4,
        "system_prompt": base.SYSTEM, "generation": config["generation"],
        "thinking": False, "cache_prompt": False, "scoring_version": base.SCORING_VERSION,
    }


def score_response(rec, config):
    payload = base.request_payload(rec, config)
    prompt = rpc("/apply-template", {"messages": payload["messages"],
                                      "chat_template_kwargs": payload["chat_template_kwargs"],
                                      "add_generation_prompt": True})["prompt"]
    prompt_tokens = len(rpc("/tokenize", {"content": prompt, "add_special": False})["tokens"])
    if prompt_tokens + config["generation"]["max_tokens"] > SLOT_CONTEXT:
        raise ValueError(f"Context exceeds the slot for {rec['variant_id']}")
    start = perf_counter()
    response = rpc("/v1/chat/completions", payload)
    elapsed = perf_counter() - start
    choice = response["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    finish = choice["finish_reason"]
    usage = response["usage"]
    if (finish not in {"stop", "length"} or not isinstance(content, str)
            or finish == "stop" and not content.strip()
            or message.get("reasoning_content") or "<think>" in content
            or response.get("truncated") or response["model"] != config["model"]
            or usage["prompt_tokens"] != prompt_tokens
            or not isinstance(usage["completion_tokens"], int) or usage["completion_tokens"] < 0
            or usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) != 0):
        raise ValueError(f"Unexpected model response for {rec['variant_id']}: {finish}")
    return {
        "request_hash": base.object_hash(payload), "preflight_prompt_tokens": prompt_tokens,
        "status": "ok" if finish == "stop" else "error",
        "error": None if finish == "stop" else "output_limit",
        "finish_reason": finish, "answer_text": content.strip(),
        "input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"],
        "elapsed_seconds": elapsed, "completed_utc": utc_now(), "response": response,
    }


def make_trials(records, ks):
    for record in records:
        for method, k, treated, elapsed in treatments(record, ks):
            trial = {
                "trial_id": trial_id(record["variant_id"], method, k),
                "question_id": record["question_id"], "variant_id": record["variant_id"],
                "noise_count": record["noise_count"], "initial_position": record["position"],
                "method": method, "k": k, "preprocess_ms": elapsed,
                "initial_paragraph_ids": [p["paragraph_id"] for p in record["paragraphs"]],
                "final_paragraph_ids": [p["paragraph_id"] for p in treated["paragraphs"]],
            }
            yield trial, treated


def run_trial(item, config, config_id, cache):
    trial, treated = item
    path = cache / f"{trial['trial_id']}.json"
    expected_request = base.object_hash(base.request_payload(treated, config))
    if path.exists():
        row = load_json(path)
        if row["request_hash"] != expected_request or row["config_id"] != config_id:
            raise ValueError(f"Cached result differs from the current run: {path}")
        return row
    row = dict(trial, config_id=config_id, **score_response(treated, config))
    base.write_json(path, row)
    return row


def group_requests(trials, config, cache):
    members, representatives = [], {}
    for trial, request in trials:
        signature = base.object_hash(base.request_payload(request, config))
        members.append((signature, trial))
        current = representatives.get(signature)
        if (current is None or (not (cache / f"{current[0]['trial_id']}.json").exists()
                                and (cache / f"{trial['trial_id']}.json").exists())):
            representatives[signature] = (trial, request)
    return members, representatives


def materialize(source, trial):
    alias = trial["trial_id"] != source["trial_id"]
    return {**source, **trial, "reused_from_trial_id": source["trial_id"] if alias else None,
            "elapsed_seconds": None if alias else source["elapsed_seconds"]}


def score_rows(rows, gold_path):
    gold = {row["question_id"]: row for row in base.read_jsonl(gold_path)}
    for row in rows:
        truth = gold[row["question_id"]]
        metrics = (base.answer_scores(row["answer_text"], truth["answer"]) if row["status"] == "ok"
                   else dict(em=0.0, f1=0.0, precision=0.0, recall=0.0))
        evidence = truth["evidence_paragraph_ids"]
        retained = set(evidence).issubset(row["final_paragraph_ids"])
        yield dict({key: value for key, value in row.items() if key != "response"},
                   **metrics, gold_answer=truth["answer"], type=truth["type"],
                   evidence_paragraph_ids=evidence, complete_support_retained=retained)


def choose_k(rows, config_id):
    options = {}
    for k in KS:
        chosen = [r for r in rows if r["method"] == "top_k" and r["k"] == k]
        options[k] = {
            "n": len(chosen), "em": mean(r["em"] for r in chosen), "f1": mean(r["f1"] for r in chosen),
            "complete_support_rate": mean(r["complete_support_retained"] for r in chosen),
            "mean_input_tokens": mean(r["input_tokens"] for r in chosen),
            "mean_total_tokens": mean(r["input_tokens"] + r["output_tokens"] for r in chosen),
            "errors": sum(r["status"] != "ok" for r in chosen),
        }
    k = min(KS, key=lambda k: (-options[k]["f1"], options[k]["mean_total_tokens"], k))
    return {
        "k": k, "options": options, "config_id": config_id, "frozen_utc": utc_now(),
        "selection": "Highest mean dev F1; ties use fewer mean total tokens, then smaller k.",
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("smoke", "dev", "test"))
    cli.add_argument("--server", type=Path, default=ASSETS / "llama-b12973/llama-server")
    cli.add_argument("--model", type=Path, default=ASSETS / "Qwen3-4B-Q4_K_M.gguf")
    cli.add_argument("--cpu", action="store_true")
    args = cli.parse_args()
    args.server, args.model = args.server.resolve(), args.model.resolve()
    split = "dev" if args.phase in {"smoke", "dev"} else "test"
    frozen_path = ROOT / "configs/member2_frozen.json"
    input_path = ROOT / f"inputs/study_{split}.jsonl"
    gold_path = ROOT / f"inputs/gold_{split}.jsonl"
    source = load_json(ROOT / "inputs/source_manifest.json")
    for p in (frozen_path, input_path, gold_path, ROOT / "vendor/baseline_core.py"):
        if base.file_hash(p) != source["inputs_sha256"][p.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Input bytes differ from verified handoff: {p.name}")
    result_root = ROOT / "results"
    out = result_root / args.phase
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    decision_path = result_root / "dev" / "k_selection.json"
    decision = load_json(decision_path) if args.phase == "test" else None
    ks = (decision["k"],) if decision else KS
    records = base.read_jsonl(input_path)
    if args.phase == "smoke":
        records = [next(r for r in records if r["noise_count"] == noise) for noise in NOISE]
    trials = sorted(make_trials(records, ks), key=lambda item: base.object_hash(item[0]["trial_id"]))
    if len({trial["trial_id"] for trial, _ in trials}) != len(trials):
        raise ValueError("Duplicate trial identity")
    frozen = load_json(frozen_path)
    runtime = runtime_identity(args, frozen)
    wall_start = perf_counter()
    with server(args, runtime, out):
        design = {"runtime": runtime, "bm25": {"k1": K1, "b": B},
                  "source_manifest_sha256": base.file_hash(ROOT / "inputs/source_manifest.json"),
                  "methods_sha256": base.file_hash(ROOT / "methods.py"),
                  "runner_sha256": base.file_hash(ROOT / "run.py")}
        config_id = base.object_hash(design)
        if decision and (decision["config_id"] != config_id or decision["k"] not in KS
                         or decision["dev_scored_sha256"] != base.file_hash(result_root / "dev" / "scored.jsonl")):
            raise ValueError("Test requires a verified dev decision from the same experiment configuration")
        members, representatives = group_requests(trials, frozen["config"], cache)
        manifest_path = out / "runtime_manifest.json"
        manifest = {"config_id": config_id, "design": design, "phase": args.phase,
                    "expected": len(trials), "unique_requests": len(representatives),
                    "test_k": decision["k"] if decision else None}
        if manifest_path.exists() and load_json(manifest_path) != manifest:
            raise ValueError(f"Existing results use a different configuration: {out}")
        base.write_json(manifest_path, manifest)
        print(f"{args.phase}: {len(trials)} trials from {len(representatives)} distinct prompts", flush=True)
        responses = {}
        with ThreadPoolExecutor(max_workers=WORKERS) as workers:
            tasks = [workers.submit(run_trial, item, frozen["config"], config_id, cache)
                     for item in representatives.values()]
            for future in as_completed(tasks):
                row = future.result()
                responses[row["request_hash"]] = row
                if len(responses) % 50 == 0 or len(responses) == len(tasks):
                    print(f"{args.phase}: {len(responses)}/{len(tasks)} distinct prompts", flush=True)
        rows = [materialize(responses[signature], trial) for signature, trial in members]

    fingerprints = {r["response"].get("system_fingerprint") for r in rows}
    if len(fingerprints) != 1 or not (next(iter(fingerprints)) or "").startswith(runtime["llama_cpp_release"] + "-"):
        raise ValueError(f"Runtime fingerprint mismatch: {fingerprints}")
    raw, scored = out / "raw.jsonl", out / "scored.jsonl"
    save_rows(raw, rows)
    scored_rows = list(score_rows(rows, gold_path))
    save_rows(scored, scored_rows)
    base.write_json(out / "run_summary.json", {
        "config_id": config_id, "phase": args.phase, "n": len(rows),
        "unique_requests": len(responses), "identical_prompt_reuses": len(rows) - len(responses),
        "errors": sum(r["status"] != "ok" for r in rows), "wall_seconds": perf_counter() - wall_start,
        "raw_sha256": base.file_hash(raw), "scored_sha256": base.file_hash(scored), "finished_utc": utc_now(),
    })
    if args.phase == "dev":
        decision = choose_k(scored_rows, config_id)
        decision["dev_scored_sha256"] = base.file_hash(scored)
        base.write_json(decision_path, decision)
        print(f"Froze k={decision['k']}", flush=True)


if __name__ == "__main__":
    main()
