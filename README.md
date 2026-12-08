# DASE7506 · Robustness to distractors in RAG

This repository contains the runnable source, fixed inputs and configurations, raw and scored predictions, and analysis for the group project. It studies how distractor count, evidence placement, BM25 reranking, and top-k filtering affect multi-hop answer quality and token cost. The data pipeline produces a study split of 50 development and 200 test questions from HotpotQA distractor validation.

| Directory | Contents |
| --- | --- |
| [`data_preparation/`](data_preparation/) | Frozen HotpotQA source snapshot, dataset construction, split, and input export |
| [`baseline/`](baseline/) | Frozen Qwen configuration, zero-distractor baseline, scorer, and CPU runner |
| [`experiments_1_2/`](experiments_1_2/) | Experiments 1 and 2 on distractor count and evidence position, with paired analyses |
| [`experiment_3/`](experiment_3/) | Experiment 3 on BM25 reranking and Top-3 filtering, with development selection and test analysis |
| [`checkpoints/`](checkpoints/) | Exact checkpoint manifest and reconstruction tool |

## Reproduce the reported results on any machine

Requires Python 3.12 or 3.13. Run from the repository root.

```shell
python -B reproduce.py
```

This runs without a network, model, or GPU. It verifies the archive hashes, rebuilds the study dataset from the included canonical snapshot, reconstructs the inputs for all three experiments, runs the baseline tests and scoring, independently recomputes condition metrics from 2,000 test records for Experiments 1 and 2 and 1,800 for Experiment 3, and regenerates the paired results for Experiment 3. Outputs go to `reproduced/`. The script copies each stage into a temporary directory to preserve the archived results.

For the full paired bootstrap in Experiments 1 and 2, historical control, and figure regeneration, install the pinned analysis dependencies and run:

```shell
python -m pip install -r requirements-figures.txt
python -B reproduce.py --figures
```

NumPy 2.1.3 and Matplotlib 3.10.0 match the original figure environment. ReportLab 4.4.9 is included for the optional PDF renderers. The stage README files document each renderer's font requirements. Source files, saved responses, manifests, CSVs, cases, and figures are included.

## Reference results

| Recorded run | Reference result |
| --- | --- |
| CPU zero-distractor baseline | EM 50.00%, F1 63.60% |
| Experiment 1, six distractors, evidence at the start | F1 60.56% |
| Experiment 2, six distractors, evidence at start / middle / end | F1 60.56% / 51.13% / 47.89% |
| Experiment 3, direct / BM25 rerank / Top-3 | F1 55.18% / 56.95% / 44.94% |
| Experiment 3, Top-3 cost and evidence trade-off | Mean total tokens reduced by 45.46%, complete evidence retained in 61.83% |

## Get the exact model checkpoint

All runs use `Qwen3-4B-Q4_K_M.gguf` from Qwen's pinned commit `bc640142c66e1fdd12af0bd68f40445458f3869b`. The full checkpoint is 2,497,280,256 bytes. See [checkpoint manifest](checkpoints/manifest.json) for the upstream URL and SHA-256.

```shell
python checkpoints/restore.py --download
```

To reconstruct from the two files attached to the GitHub Release, download both parts into one local directory, then run:

```shell
python checkpoints/restore.py --parts-dir /path/to/release-assets
python checkpoints/restore.py --verify
```

The default output is `models/Qwen3-4B-Q4_K_M.gguf`. The tool verifies the individual parts and the assembled original file. Use `--out` to place the model at another path. The Release attachments can be uploaded separately from the source tree.

## Rerun model inference

Use a separate copy of the repository for fresh inference runs so that the published raw records remain available for offline verification. All runners use a local llama.cpp server. Development/test splits, recorded prompts, hardware identities, and inference parameters are in the stage directories. A different backend or build can yield different generations even with the same weights and seed.

### Zero-distractor baseline · Windows CPU

In `baseline/`, run the following in PowerShell. The setup downloads and verifies the pinned llama.cpp `b12973` Windows CPU binary and the exact GGUF. If you reconstructed the checkpoint above, first put it in `baseline/models/` to reuse it.

```powershell
python -B scripts/setup_local.py
python -B run.py run --split study_dev --input data/model/study_dev_d0.jsonl --gold data/gold/study_dev.jsonl --out reproduced/dev
python -B run.py run --split study_test --input data/model/study_test_d0.jsonl --gold data/gold/study_test.jsonl --out reproduced/test_d0
```

The original frozen configuration is supplied. The published zero-distractor baseline used four CPU threads and 200 test questions.

### Experiments 1 and 2 · Windows GPU with Vulkan

In a working copy, switch to `experiments_1_2/` and run the first block in one PowerShell terminal. Keep the server running for the second block. The setup uses the pinned `b12973` Windows Vulkan release. An existing verified GGUF can be placed directly in the `.local/` directory at the repository root.

```powershell
python -B scripts/model_server.py setup
python -B scripts/model_server.py serve
```

From a second PowerShell terminal in the same working copy:

```powershell
Rename-Item results results_archived
python -B scripts/run_experiment.py dev
python -B scripts/run_experiment.py test
python -B scripts/verify_results.py
python -B scripts/analysis_results.py
```

The published configuration used an RTX 4070 Laptop GPU, four parallel slots, and 4,096 tokens per slot. It tests 200 questions in 10 conditions including the same-backend zero-distractor reference. The stored historical control retains the separate Windows CPU baseline.

### Experiment 3 · Linux GPU with CUDA 12.4

Use a V100-class CUDA host supported by the original runner. In a working copy, switch to `experiment_3/`. The setup compiles the pinned llama.cpp `b12973` commit for `sm_70` and verifies the model. The build requires Git, CMake, a C/C++ compiler, the CUDA 12.4 compiler, curl, and sha256sum. If the GGUF was restored separately, point `MEMBER4_MODEL` to its absolute path.

```bash
mv results results_archived
# Optional: export MEMBER4_MODEL=/absolute/path/to/Qwen3-4B-Q4_K_M.gguf
bash v100.sh setup
bash v100.sh smoke
bash v100.sh dev
bash v100.sh test
bash v100.sh verify
```

Development F1 selects k before testing. The archived run selected k=3 and used a Tesla V100S, CUDA 12.4, and four 4,096-token slots. The 1,800 test records correspond to 1,680 distinct model requests. Identical prompts share a measured response. Reaching the 128-token output cap counts as zero on EM and F1 under the archived scoring policy.

## Data and attribution

The included HotpotQA source is the canonical form of a pinned `distractor/validation` Parquet snapshot. To fetch and convert the upstream Parquet again, install `data_preparation/requirements-optional.txt` and run `python scripts/download_source.py --out /path/to/fresh-snapshot.json.gz` from `data_preparation/`. For the default workflow, the verified source snapshot is already included.

HotpotQA and the modified study data are distributed under CC BY-SA 4.0. The project derived fixed train-free development/test splits, paragraph variants, evidence positions, and candidate subsets. Attribution, source links, and modification details are in [the data provenance and license](data_preparation/docs/SOURCES_AND_LICENSE.md) and [the dataset manifest](data_preparation/manifest.json). Code and dependency notices are distributed alongside the relevant sources. Qwen weights use Apache-2.0 and llama.cpp uses MIT.

The archived result tables are available to cite in the team report. Include the public repository URL in its abstract and list individual contributions in the report’s contribution statement.
