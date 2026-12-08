"""Run the paired HotpotQA conditions against a verified local llama.cpp server."""
import argparse
import concurrent.futures
import contextlib
import datetime
import http.client
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
import baseline_core as base

CONDITIONS = {(0, "begin")} | {(n, p) for n in (2, 4, 6) for p in ("begin", "middle", "end")}


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def get_json(url):
    return local_json(url)


def local_json(url, value=None, timeout=600):
    target = urlsplit(url)
    if target.scheme != "http" or target.hostname != "127.0.0.1" or target.query:
        raise ValueError("Expected a direct local HTTP service")
    connection = http.client.HTTPConnection(target.hostname, target.port, timeout=timeout)
    try:
        body = json.dumps(value).encode("utf8") if value is not None else None
        method = "POST" if body is not None else "GET"
        connection.request(method, target.path, body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local inference HTTP {response.status}: {response.read()[:300]!r}")
        return json.load(response)
    finally:
        connection.close()


def append_line(handle, obj):
    handle.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
    handle.flush()


@contextlib.contextmanager
def run_lock(path):
    # OS-scoped locks release on process exit, including interrupted runs.
    with path.open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def load_inputs(split):
    path = ROOT / "inputs" / f"study_{split}.jsonl"
    records = base.read_jsonl(path)
    cells = {(r["question_id"], r["noise_count"], r["position"]) for r in records}
    expected_questions = 200 if split == "test" else 50
    questions = {r["question_id"] for r in records}
    if len(questions) != expected_questions or len(records) != len(cells) or cells != {
        (qid, n, p) for qid in questions for n, p in CONDITIONS
    }:
        raise ValueError("Unexpected paired design")
    if split == "dev":
        # Select by input length and ID alone. Include every cell and the longest examples.
        ordered = sorted(records, key=lambda r: (-sum(len(x["text"]) for x in r["paragraphs"]), r["variant_id"]))
        longest = [next(r for r in ordered if (r["noise_count"], r["position"]) == c) for c in sorted(CONDITIONS)]
        extra = sorted(records, key=lambda r: r["variant_id"])[:10]
        records = list({r["variant_id"]: r for r in longest + extra}.values())
    return path, records


def frozen_design(args, source, phase, server_props, models):
    frozen = json.loads((ROOT / "inputs/member2_frozen.json").read_text(encoding="utf8"))
    config = frozen["config"]
    ids = [m["id"] for m in models["data"]]
    if config["model"] not in ids or frozen["system_prompt"] != base.SYSTEM:
        raise ValueError(f"Model identity or prompt mismatch: {ids}")
    settings = server_props["default_generation_settings"]
    context = settings["n_ctx"]
    if context < 2048 or server_props.get("total_slots", 0) < args.workers:
        raise ValueError("Unexpected per-slot context or concurrency")
    if not (ROOT / "configs/server_identity.json").exists():
        raise ValueError("Missing verified server identity; see README")
    identity = json.loads((ROOT / "configs/server_identity.json").read_text(encoding="utf8"))
    if identity["model_sha256"] != config["model_sha256"]:
        raise ValueError("Wrong model bytes")
    design = {
        "model": config["model"], "model_sha256": config["model_sha256"],
        "model_revision": config["model_revision"], "generation": config["generation"],
        "prompt_version": "question-passages-short-answer-v1", "system_prompt": base.SYSTEM,
        "enable_thinking": False, "cache_prompt": False,
        "chat_template_sha256": base.object_hash(server_props.get("chat_template")),
        "concurrency": args.workers, "server_slots": server_props["total_slots"], "context_per_slot": context,
        "transport": "direct local HTTP via http.client",
        "server_identity": identity, "scoring_version": base.SCORING_VERSION,
        "condition_order": "stable SHA-256 order of variant ID", "method": "concat",
    }
    result_dir = ROOT / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    path = result_dir / ("run_manifest.json" if phase == "test" else "dev_manifest.json")
    signature = {"phase": phase, "input_file_sha256": base.file_hash(source),
                 "config_id": base.object_hash(design), "design": design}
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf8"))
        if any(manifest.get(k) != v for k, v in signature.items()):
            raise ValueError("Input or configuration changed within this result directory")
    else:
        manifest = dict(signature, frozen_utc=utc_now(), invocations=[])
        base.write_json(path, manifest)
    return config, manifest, path


def infer(record, config, manifest, url):
    start = time.perf_counter()
    payload = base.request_payload(record, config)
    render_ms = (time.perf_counter() - start) * 1000
    signature = base.object_hash(payload)
    rendered = local_json(url + "/apply-template", {"messages": payload["messages"],
                              "chat_template_kwargs": payload["chat_template_kwargs"], "add_generation_prompt": True})
    tokenized = local_json(url + "/tokenize", {"content": rendered["prompt"], "add_special": False})
    expected_tokens = len(tokenized["tokens"])
    if expected_tokens + config["generation"]["max_tokens"] > manifest["design"]["context_per_slot"]:
        raise ValueError("Full prompt exceeds the per-slot context limit")
    started = time.perf_counter()
    response = local_json(url + "/v1/chat/completions", payload)
    elapsed = time.perf_counter() - started
    choice = response["choices"][0]
    message = choice["message"]
    answer = message["content"].strip()
    usage = response["usage"]
    tokens, generated = usage["prompt_tokens"], usage["completion_tokens"]
    finish = choice["finish_reason"]
    if (finish not in ("stop", "length") or not answer or message.get("reasoning_content")
            or "<think>" in answer or tokens < 1 or generated < 1 or response.get("truncated")
            or tokens + config["generation"]["max_tokens"] > manifest["design"]["context_per_slot"]):
        raise ValueError(f"Invalid response or context overflow for {record['variant_id']}: {choice['finish_reason']}")
    ids = [p["paragraph_id"] for p in record["paragraphs"]]
    return {
        "question_id": record["question_id"], "variant_id": record["variant_id"],
        "data_version": "1.0.0", "config_id": manifest["config_id"], "noise_count": record["noise_count"],
        "position": record["position"], "initial_position": record["position"], "method": "concat",
        "model": config["model"], "paragraph_ids": ids, "final_paragraph_ids": ids,
        "answer_text": answer, "input_tokens": tokens, "output_tokens": generated,
        "status": "ok" if finish == "stop" else "error",
        "error": None if finish == "stop" else "output_limit",
        "preprocess_ms": render_ms, "elapsed_seconds": elapsed, "completed_utc": utc_now(),
        "request_hash": signature, "preflight_prompt_tokens": expected_tokens, "response": response,
    }


def read_journal(journal, manifest, allowed):
    if not journal.exists():
        return {}
    # An interrupted append can leave only the final line incomplete. Save that fragment for audit.
    with journal.open("rb+") as f:
        while True:
            start = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                try:
                    json.loads(line)
                except (UnicodeError, ValueError):
                    journal.with_suffix(".partial").write_bytes(line)
                    f.truncate(start)
                else:
                    f.write(b"\n")
                break
    records = base.read_jsonl(journal)
    found = {}
    for r in records:
        key = r["variant_id"]
        if key not in allowed or key in found or r["config_id"] != manifest["config_id"]:
            raise ValueError(f"Inconsistent journal at {key}")
        found[key] = r
    return found


def score(records, found, phase):
    # The generation stage has finished before the reference file is opened.
    gold = {r["question_id"]: r for r in base.read_jsonl(ROOT / "inputs" / f"gold_{phase}.jsonl")}
    out = ROOT / "results" / f"study_{phase}.jsonl"
    temp = out.with_suffix(".tmp")
    with temp.open("w", encoding="utf8") as f:
        for rec in records:
            result = dict(found[rec["variant_id"]])
            response = result.pop("response")
            truth = gold[result["question_id"]]
            retained = set(truth["evidence_paragraph_ids"]).issubset(result["paragraph_ids"])
            if not retained:
                raise ValueError("Missing supporting document")
            metrics = base.answer_scores(result["answer_text"], truth["answer"]) if result["status"] == "ok" else {
                "em": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
            result.update(answer=truth["answer"], type=truth["type"], finish_reason=response["choices"][0]["finish_reason"],
                          complete_support_retained=retained, **metrics)
            append_line(f, result)
    temp.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "test"))
    parser.add_argument("--port", type=int, default=18767)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    results = ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)
    with run_lock(results / f".{args.phase}.lock"):
        run(args)


def run(args):
    url = f"http://127.0.0.1:{args.port}"
    source, records = load_inputs(args.phase)
    config, manifest, manifest_path = frozen_design(args, source, args.phase, get_json(url + "/props"),
                                                    get_json(url + "/v1/models"))
    if args.phase == "test":
        dev = json.loads((ROOT / "results/dev_manifest.json").read_text(encoding="utf8"))
        if dev["config_id"] != manifest["config_id"] or not dev.get("completed_utc"):
            raise ValueError("Complete the development smoke run with matching settings first")
    journal = ROOT / "results" / f"raw_{args.phase}.jsonl"
    found = read_journal(journal, manifest, {r["variant_id"] for r in records})
    todo = sorted((r for r in records if r["variant_id"] not in found), key=lambda r: base.object_hash(r["variant_id"]))
    print(f"{args.phase}: {len(found)} saved, {len(todo)} remaining", flush=True)
    if not todo and manifest.get("completed_utc"):
        scored = ROOT / "results" / f"study_{args.phase}.jsonl"
        if not scored.exists() or base.file_hash(scored) != manifest["scored_sha256"]:
            score(records, found, args.phase)
            if base.file_hash(scored) != manifest["scored_sha256"]:
                raise ValueError("Existing results differ from manifest")
        return
    start = time.perf_counter()
    attempts = 0
    invocation = {"started_utc": utc_now(), "previously_completed": len(found)}
    manifest["invocations"].append(invocation)
    base.write_json(manifest_path, manifest)
    log_path = journal.with_suffix(".errors.jsonl")
    with journal.open("a", encoding="utf8") as handle, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        pending_records = iter(todo)
        futures = {}

        def submit_one():
            rec = next(pending_records, None)
            if rec:
                futures[pool.submit(infer, rec, config, manifest, url)] = (rec, 1)

        for _ in range(args.workers):
            submit_one()
        while futures:
            finished, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
            for task in finished:
                rec, attempt = futures.pop(task)
                attempts += 1
                try:
                    result = task.result()
                except Exception as exc:
                    with log_path.open("a", encoding="utf8") as errors:
                        append_line(errors, {"variant_id": rec["variant_id"], "utc": utc_now(), "attempt": attempt,
                                             "error": repr(exc)})
                    if attempt >= 3:
                        raise
                    futures[pool.submit(infer, rec, config, manifest, url)] = (rec, attempt + 1)
                    continue
                append_line(handle, result)
                found[result["variant_id"]] = result
                if len(found) % 100 == 0 or len(found) == len(records):
                    print(f"{len(found)}/{len(records)} after {time.perf_counter()-start:.1f} s", flush=True)
                submit_one()
    invocation.update(finished_utc=utc_now(), wall_seconds=time.perf_counter()-start, request_attempts=attempts)
    score(records, found, args.phase)
    successful = sum(r["status"] == "ok" for r in found.values())
    manifest.update(completed_utc=utc_now(), completed=len(found), successful=successful,
                    errors=len(found)-successful, expected=len(records),
                    failure_policy="Non-stop output-limit responses are saved and assigned zero EM/F1 on the full denominator.",
                    scored_sha256=base.file_hash(ROOT / "results" / f"study_{args.phase}.jsonl"))
    base.write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
