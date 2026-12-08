"""Verify, download, or reconstruct the exact Qwen checkpoint."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

MANIFEST = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
BLOCK = 8 * 1024**2


def check(path, spec):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        while block := stream.read(BLOCK):
            digest.update(block)
    if path.stat().st_size != spec["bytes"] or digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--parts-dir", type=Path, help="Directory containing both GitHub Release assets.")
    mode.add_argument("--download", action="store_true", help="Download from the pinned official Qwen revision.")
    mode.add_argument("--verify", action="store_true", help="Verify an existing complete checkpoint.")
    parser.add_argument("--out", type=Path, default=Path("models") / MANIFEST["name"])
    args = parser.parse_args()
    target = args.out
    if target.exists() or args.verify:
        check(target, MANIFEST)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".downloading")
        if partial.exists():
            raise FileExistsError(partial)
        try:
            with partial.open("xb") as dest:
                if args.parts_dir:
                    for part in MANIFEST["parts"]:
                        path = args.parts_dir / part["name"]
                        check(path, part)
                        with path.open("rb") as stream:
                            shutil.copyfileobj(stream, dest, BLOCK)
                else:
                    with urlopen(MANIFEST["upstream_url"], timeout=90) as stream:
                        shutil.copyfileobj(stream, dest, BLOCK)
            check(partial, MANIFEST)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    print(f"PASS: exact checkpoint verified: {target}")


if __name__ == "__main__":
    main()
