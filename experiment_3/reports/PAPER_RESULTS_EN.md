# Experiment 3 — Passage reranking and filtering

## Methods

Experiment 3 used the same 200 HotpotQA study questions at each of three noise levels (2, 4, and 6 extra documents). The initial candidate order placed the two complete supporting documents together in the middle. Direct concatenation preserved that order. Full reranking reordered all candidates by BM25, and top-3 retained only the highest-ranked documents. Retrieval features were limited to the question, passage title, and passage text. BM25 statistics were computed within each candidate list (k1=1.2, b=0.75), using stable initial order for ties. We selected k by mean answer F1 on 150 variants from the 50 development questions before evaluating the 600 test variants. Mean total tokens and then the smaller k served as tie breakers.

All three methods used the same frozen Qwen3-4B Q4_K_M weights, prompt, generation settings, and HotpotQA answer EM/F1 implementation. To hold the inference environment constant, direct concatenation and both interventions were evaluated on NVIDIA V100 CUDA with llama.cpp b12973. The test comprises 1,800 trials, with 1,680 distinct model requests. Exactly matching payloads share one measured response. A response reaching the 128-token cap remains in the denominator with zero EM and F1. Complete support requires both annotated supporting documents in the final input. Input and output token counts are returned by the inference engine.

## Results

Across the three equally sized noise conditions, direct concatenation obtained 43.00% EM and 55.18% F1. Full reranking obtained 45.00% EM and 56.95% F1 while retaining both support documents in 100.00% of trials. Its mean input was 900.74 tokens, compared with 900.74 for direct concatenation. Top-3 obtained 35.17% EM and 44.94% F1, retained both supporting documents in 61.83% of trials, and reduced mean total tokens from 906.92 to 494.66 (45.46%).

Paired by question, the F1 change from direct concatenation was +1.77 pp for full reranking (95% bootstrap interval -2.17 to +5.64) and -10.24 pp for top-3 (-15.59 to -5.51). The rank-only F1 interval includes zero, while the top-3 F1 interval is entirely below zero. Complete support with top-3 fell from 73.50% at two distractors to 51.50% at six. The bootstrap resampled question IDs and retained all of a question's condition-level observations. These results describe a single quantized model and a controlled setting where the initial candidate pool already contains complete support.

| Extra passages | Method | Trials | EM | F1 | Complete support | Input tokens | Output tokens | Total tokens | Output capped |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | concat | 200 | 46.00% | 58.84% | 100.00% | 604.66 | 5.83 | 610.49 | 1 |
| 2 | rank_all | 200 | 45.00% | 57.94% | 100.00% | 604.66 | 5.08 | 609.74 | 0 |
| 2 | top_k | 200 | 38.00% | 49.22% | 73.50% | 478.62 | 5.42 | 484.03 | 0 |
| 4 | concat | 200 | 44.00% | 55.94% | 100.00% | 897.65 | 6.55 | 904.21 | 2 |
| 4 | rank_all | 200 | 46.00% | 57.80% | 100.00% | 897.65 | 5.11 | 902.76 | 0 |
| 4 | top_k | 200 | 34.50% | 44.09% | 60.50% | 492.61 | 4.76 | 497.37 | 0 |
| 6 | concat | 200 | 39.00% | 50.75% | 100.00% | 1199.89 | 6.17 | 1206.06 | 1 |
| 6 | rank_all | 200 | 44.00% | 55.10% | 100.00% | 1199.89 | 5.27 | 1205.16 | 0 |
| 6 | top_k | 200 | 33.00% | 41.50% | 51.50% | 497.87 | 4.70 | 502.57 | 0 |
