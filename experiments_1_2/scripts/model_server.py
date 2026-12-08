"""Set up or run the pinned Windows Vulkan Qwen server for the member 3 study."""

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import socket
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS = PACKAGE.parent / ".local"
MODEL = "Qwen3-4B-Q4_K_M.gguf"
RUNTIME = "llama-b12973-bin-win-vulkan-x64.zip"
REVISION = "bc640142c66e1fdd12af0bd68f40445458f3869b"
MODEL_URL = f"https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/{REVISION}/{MODEL}"
RUNTIME_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/b12973/{RUNTIME}"
MODEL_SHA = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
RUNTIME_SHA = "773341304d3cec928b746586ecc2d7d08a8a03e12dbaef13bc01b5353b1de87e"
MODEL_SIZE = 2497280256
CHUNK = 16 * 1024**2


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
        return h.hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA256 mismatch for {path}")


def download_model(assets):
    target = assets / MODEL
    if target.is_file() and target.stat().st_size == MODEL_SIZE:
        check(target, MODEL_SHA)
        return
    parts = assets / "model_parts"
    parts.mkdir(exist_ok=True)

    def fetch(index):
        start = index * CHUNK
        end = min(start + CHUNK, MODEL_SIZE) - 1
        path = parts / f"{index:04d}.part"
        if path.exists() and path.stat().st_size == end - start + 1:
            return path
        scratch = path.with_suffix(".download")
        for attempt in range(4):
            try:
                # A unique official URL per range avoids intermediary range-cache ambiguity.
                req = urllib.request.Request(
                    f"{MODEL_URL}?download=true&part={index}&attempt={attempt}",
                    headers={"Range": f"bytes={start}-{end}"},
                )
                with urllib.request.urlopen(req, timeout=60) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{MODEL_SIZE}":
                        raise ValueError(f"Unexpected range response for part {index}")
                    with scratch.open("wb") as out:
                        shutil.copyfileobj(response, out, 1024**2)
                if scratch.stat().st_size != end - start + 1:
                    raise ValueError(f"Incomplete part {index}")
                scratch.replace(path)
                return path
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(fetch, i) for i in range((MODEL_SIZE + CHUNK - 1) // CHUNK)]
        for n, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            future.result()
            if n % 10 == 0:
                print(f"Downloaded {n}/{len(futures)} model parts", flush=True)
    joined = target.with_suffix(".assembling")
    with joined.open("wb") as dest:
        for future in futures:
            with future.result().open("rb") as source:
                shutil.copyfileobj(source, dest, 4 * 1024**2)
    check(joined, MODEL_SHA)
    joined.replace(target)
    for future in futures:
        future.result().unlink()
    parts.rmdir()


def setup(assets):
    assets.mkdir(parents=True, exist_ok=True)
    archive = assets / RUNTIME
    if not archive.exists():
        part = archive.with_suffix(".download")
        urllib.request.urlretrieve(RUNTIME_URL, part)
        check(part, RUNTIME_SHA)
        part.replace(archive)
    check(archive, RUNTIME_SHA)
    with zipfile.ZipFile(archive) as z:
        runtime = (assets / "runtime").resolve()
        for name in z.namelist():
            if not (runtime / name).resolve().is_relative_to(runtime):
                raise ValueError("Unsafe ZIP entry")
        z.extractall(runtime)
    download_model(assets)
    print("Pinned model and runtime verified.", flush=True)


def serve(args):
    assets = args.assets.resolve()
    exe = assets / "runtime" / "llama-server.exe"
    archive = assets / RUNTIME
    model = assets / MODEL
    check(model, MODEL_SHA)
    check(archive, RUNTIME_SHA)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            path = assets / "runtime" / info.filename
            if digest(path) != hashlib.sha256(z.read(info)).hexdigest():
                raise ValueError(f"Modified runtime asset: {info.filename}")
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    devices = subprocess.check_output([str(exe), "--list-devices"], text=True,
                                      stderr=subprocess.STDOUT, creationflags=hidden)
    gpu = next((ln.strip() for ln in devices.splitlines() if ln.lstrip().startswith(args.device + ":")), None)
    if not gpu:
        raise ValueError(f"Requested GPU absent from device list: {devices}")
    # Fail before reading health from an unrelated service that already owns this port.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    flags = ["--alias", "Qwen3-4B-Q4_K_M", "--host", "127.0.0.1", "--port", str(args.port),
             "-c", "16384", "-t", "4", "-tb", "4", "-ngl", "all", "--device", args.device,
             "--parallel", "4", "--jinja", "--chat-template-kwargs", '{"enable_thinking":false}',
             "--reasoning-budget", "0", "--no-context-shift", "--no-cache-prompt", "--no-warmup"]
    command = [str(exe), "-m", str(model), *flags]
    logs = assets / "server.log"
    base = f"http://127.0.0.1:{args.port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with logs.open("a", encoding="utf-8") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=log, stdin=subprocess.DEVNULL, creationflags=hidden)
    try:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited with {proc.returncode}; inspect {logs}")
            try:
                with opener.open(base + "/health", timeout=2) as response:
                    if json.load(response)["status"] == "ok":
                        break
            except OSError:
                pass
            time.sleep(0.5)
        else:
            raise TimeoutError(f"Server did not start; inspect {logs}")
        with opener.open(base + "/v1/models", timeout=5) as response:
            if "Qwen3-4B-Q4_K_M" not in [m["id"] for m in json.load(response)["data"]]:
                raise ValueError("Model alias mismatch")
        identity = {
            "model": "Qwen3-4B-Q4_K_M", "model_revision": REVISION, "model_sha256": MODEL_SHA,
            "model_url": MODEL_URL, "runtime_release": "b12973", "runtime_sha256": digest(exe),
            "runtime_archive_sha256": RUNTIME_SHA, "runtime_url": RUNTIME_URL, "backend": "Vulkan",
            "gpu": gpu.split(" (")[0], "parallel": 4, "context_total": 16384, "context_per_slot": 4096,
            "argv": ["runtime/llama-server.exe", "-m", MODEL, *flags],
            "argv_working_directory": "asset directory supplied to --assets",
        }
        record = PACKAGE / "configs" / "server_identity.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
        print(f"Listening on {base} (PID {proc.pid})", flush=True)
        if not args.detach:
            proc.wait()
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("setup", "serve"))
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--port", type=int, default=18767)
    parser.add_argument("--device", default="Vulkan0")
    parser.add_argument("--detach", action="store_true")
    opts = parser.parse_args()
    if opts.action == "setup":
        setup(opts.assets.resolve())
    else:
        serve(opts)
