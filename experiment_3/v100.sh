#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  echo "Usage: bash v100.sh setup|smoke|dev|test|verify"
  echo "Optional: MEMBER4_ASSET_DIR, MEMBER4_MODEL, MEMBER4_BUILD_JOBS"
}

phase="${1:-help}"
case "$phase" in
  help|-h|--help) usage; exit 0 ;;
  setup|smoke|dev|test|verify) ;;
  *) usage >&2; exit 2 ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")"
export PATH=/usr/local/cuda-12.4/bin:/root/miniconda3/bin:$PATH
if [[ "$phase" == verify ]]; then
  python3 -B analyze.py
  python3 -B write_handoff.py
  exit 0
fi

[[ "$(uname -s)" == Linux ]] || { echo 'The V100 CUDA runner requires Linux.' >&2; exit 1; }
assets="${MEMBER4_ASSET_DIR:-"$PWD/.v100-assets"}"
mkdir -p "$assets"
assets="$(cd "$assets" && pwd)"
source_dir="$assets/llama.cpp-b12973"
build_dir="$source_dir/build-sm70"
server="$build_dir/bin/llama-server"
model="${MEMBER4_MODEL:-"$assets/Qwen3-4B-Q4_K_M.gguf"}"
model_sha=7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5
model_url='https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf'

if [[ "$phase" == setup ]]; then
  for cmd in nvidia-smi nvcc git cmake curl python3 sha256sum; do
    command -v "$cmd" >/dev/null || { echo "Missing $cmd. Use a CUDA 12.4 development image." >&2; exit 1; }
  done
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$assets/gpu.txt"
  grep -q 'V100' "$assets/gpu.txt" || { echo 'The configured instance did not expose a V100.' >&2; exit 1; }
  nvcc --version | tee "$assets/cuda_toolkit.txt"
  grep -q 'release 12\.4,' "$assets/cuda_toolkit.txt" || { echo 'This bundle targets CUDA 12.4.' >&2; exit 1; }
  if [[ ! -d "$source_dir/.git" ]]; then
    git clone --depth 1 --branch b12973 --single-branch https://github.com/ggml-org/llama.cpp.git "$source_dir"
  fi
  git -C "$source_dir" rev-parse HEAD | tee "$assets/llama_commit.txt"
  grep -qx '59b716523f1ba73be12a9f0f51eb4c072b7fa523' "$assets/llama_commit.txt" || { echo 'Unexpected llama.cpp checkout.' >&2; exit 1; }
  cmake -S "$source_dir" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70-real \
    -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DLLAMA_BUILD_NUMBER=12973 -DLLAMA_BUILD_COMMIT=59b716523 \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF 2>&1 | tee "$assets/configure.log"
  cmake --build "$build_dir" --target llama-server --parallel "${MEMBER4_BUILD_JOBS:-6}" \
    2>&1 | tee "$assets/build.log"
  "$server" --version 2>&1 | tee "$assets/server_version.txt"
  "$server" --list-devices 2>&1 | tee "$assets/devices.txt"
  grep -Eq 'CUDA0:.*V100' "$assets/devices.txt" || { echo 'llama-server did not recognize V100 CUDA.' >&2; exit 1; }
  if [[ ! -f "$model" ]]; then
    if [[ -n "${MEMBER4_MODEL:-}" ]]; then
      echo "The specified model path does not exist: $model" >&2; exit 1
    fi
    curl -fLsS --retry 2 --continue-at - --output "$model.part" "$model_url"
    printf '%s  %s\n' "$model_sha" "$model.part" | sha256sum --check
    mv "$model.part" "$model"
  fi
  printf '%s  %s\n' "$model_sha" "$model" | sha256sum --check
  echo 'Setup verified. Next stage: bash v100.sh smoke'
else
  [[ -x "$server" && -f "$model" ]] || { echo 'Build the V100 runtime first with bash v100.sh setup.' >&2; exit 1; }
  python3 -u -B run.py "$phase" --server "$server" --model "$model"
fi
