"""Reproduce primary reported results from the archived records without a GPU."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
STAGES = ("data_preparation", "baseline", "experiments_1_2", "experiment_3")
# The archived input builders expect their original ZIP and directory names.
ARCHIVE_NAMES = tuple(f"member{i}_handoff" for i in range(1, 5))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(root, *command):
    subprocess.run([sys.executable, "-B", *map(str, command)], cwd=root, check=True)


def verify_files(path, manifest):
    for filename, expected in manifest.items():
        if digest(path / filename) != expected:
            raise ValueError(f"SHA-256 mismatch: {path / filename}")


def verify_dataset(temp, member):
    rebuilt = temp / "rebuilt_data"
    run(member, "scripts/validate_dataset.py")
    run(member, "scripts/build_dataset.py", "--out", rebuilt)
    verify_files(rebuilt, load(member / "manifest.json")["data_sha256"])


def verify_derived_inputs(temp, members):
    for member in members[:3]:
        with ZipFile(temp / f"{member.name}.zip", "w", ZIP_DEFLATED) as bundle:
            for path in member.rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts:
                    bundle.write(path, path.relative_to(temp))
    member3, member4 = members[2:]
    rebuilt3 = temp / "reconstructed_member3"
    run(member3, "scripts/prepare_inputs.py", "--member1", temp / "member1_handoff.zip",
        "--member2", temp / "member2_handoff.zip", "--out", rebuilt3)
    verify_files(rebuilt3, load(member3 / "inputs/source_verification.json")["output_sha256"])
    rebuilt4 = temp / "reconstructed_member4"
    rebuilt4.mkdir()
    for source in ("prepare.py", "methods.py"):
        shutil.copy2(member4 / source, rebuilt4 / source)
    run(rebuilt4, "prepare.py", temp)
    verify_files(rebuilt4, load(member4 / "inputs/source_manifest.json")["inputs_sha256"])


def verify_baseline(member, out):
    run(member, "-m", "unittest", "discover", "-s", "tests", "-v")
    run(member, "scripts/verify_handoff.py")
    for split, name in (("dev", "dev_final"), ("test", "test_d0")):
        original = member / "results" / name
        target = out / "baseline" / name
        run(member, "run.py", "evaluate", "--input", original / "inputs.jsonl",
            "--predictions", original / "predictions.jsonl", "--gold",
            member / "data" / "gold" / f"study_{split}.jsonl", "--out", target)
        if load(target / "summary.json") != load(original / "summary.json"):
            raise ValueError(f"Baseline summary changed: {name}")


def verify_experiments_1_2(member, output, figures):
    original = member / "reports" / "condition_summary.csv"
    with original.open(encoding="utf-8-sig", newline="") as f:
        expected = {(int(r["noise_count"]), r["position"]): r for r in csv.DictReader(f)}
    run(member, "scripts/verify_results.py")
    groups = defaultdict(list)
    with (member / "results/study_test.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            groups[(row["noise_count"], row["position"])].append(row)
    fields = ["noise_count", "position", "n", "em_pct", "f1_pct", "mean_input_tokens", "mean_output_tokens"]
    with (output / "condition_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for (noise, pos), rows in sorted(groups.items()):
            result = dict(noise_count=noise, position=pos, n=len(rows),
                          em_pct=100 * mean(r["em"] for r in rows), f1_pct=100 * mean(r["f1"] for r in rows),
                          mean_input_tokens=mean(r["input_tokens"] for r in rows),
                          mean_output_tokens=mean(r["output_tokens"] for r in rows))
            if any(abs(result[k] - float(expected[noise, pos][k])) > 1e-9 for k in fields[2:]):
                raise ValueError(f"Experiments 1 and 2 summary changed: {noise}, {pos}")
            writer.writerow(result)
    if set(groups) != set(expected) or sum(map(len, groups.values())) != 2000:
        raise ValueError("Experiments 1 and 2 condition coverage differs")
    if figures:
        run(member, "scripts/analysis_results.py")
        for name in ("condition_summary.csv", "paired_contrasts.csv", "historical_control.csv", "answer_quality.png"):
            shutil.copy2(member / "reports" / name, output / name)


def verify_experiment_3(member, output):
    names = ("condition_summary.csv", "paired_contrasts.csv", "dev_summary.csv")
    frozen = {name: digest(member / "reports" / name) for name in names}
    run(member, "analyze.py")
    verify_files(member / "reports", frozen)
    for name in names:
        shutil.copy2(member / "reports" / name, output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced")
    parser.add_argument("--figures", action="store_true", help="Also regenerate paired analyses and figures for Experiments 1 and 2.")
    args = parser.parse_args()
    out = args.out.resolve()
    for name in ("experiments_1_2", "experiment_3"):
        (out / name).mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="dase7506-") as name:
        temp = Path(name)
        for stage, member in zip(STAGES, ARCHIVE_NAMES, strict=True):
            source = ROOT / stage
            verify_files(source, load(source / "SHA256SUMS.json"))
            shutil.copytree(source, temp / member, ignore=shutil.ignore_patterns("runtime", "models", ".v100-assets", "cache"))
        m1, m2, m3, m4 = (temp / member for member in ARCHIVE_NAMES)
        verify_dataset(temp, m1)
        verify_derived_inputs(temp, [m1, m2, m3, m4])
        verify_baseline(m2, out)
        verify_experiments_1_2(m3, out / "experiments_1_2", args.figures)
        verify_experiment_3(m4, out / "experiment_3")
    print(f"PASS: dataset and all experiments reproduced from saved records. Outputs: {out}")


if __name__ == "__main__":
    main()
