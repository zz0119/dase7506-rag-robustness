"""Build and verify the distributable ZIP from the completed experiment."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def excluded(path):
    return any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(ROOT).parts)


def main():
    required = ["reports/成员3实验报告.pdf", "reports/condition_summary.csv", "reports/paired_contrasts.csv",
                "reports/answer_quality.png", "reports/RESULTS_ZH.md", "reports/PAPER_RESULTS_EN.md",
                "reports/qualitative_cases.json", "reports/historical_control.csv", "results/validation.json",
                "results/study_test.jsonl", "results/raw_test.jsonl", "README.md"]
    for name in required:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(name)
    verification = json.loads((ROOT / "results/validation.json").read_text(encoding="utf8"))
    if verification["test"]["variants"] != 2000:
        raise ValueError("Incomplete formal study")
    files = sorted(path for path in ROOT.rglob("*") if path.is_file() and not excluded(path)
                   and path.name != "SHA256SUMS.json")
    checksums = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest = ROOT / "SHA256SUMS.json"
    manifest.write_text(json.dumps(checksums, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    archive = ROOT.parent / "member3_handoff.zip"
    tmp = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as target:
        for path in files + [manifest]:
            target.write(path, path.relative_to(ROOT.parent))
    with zipfile.ZipFile(tmp) as target:
        for path in files + [manifest]:
            member = path.relative_to(ROOT.parent).as_posix()
            if target.read(member) != path.read_bytes():
                raise ValueError(f"Archive verification failed for {member}")
    tmp.replace(archive)
    print(f"{archive.name}: verified {len(files)+1} files, {archive.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
