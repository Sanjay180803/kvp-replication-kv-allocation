# KVP replication + learned KV-cache allocation (EE599 RL & LLMs)

This repo has our replication of Apple's **KV Policy (KVP)**, from "learned KV-cache eviction with per-head RL agents" ([paper, arXiv 2602.10238](https://arxiv.org/abs/2602.10238), [code](https://github.com/apple/ml-learning-to-evict)). We ran it on **Qwen2.5-7B-Instruct** with **RULER-4K**, using a single GPU on USC CARC.

It is the starting point for our own project: an RL allocator that splits a fixed KV-cache budget across the 112 KV heads, on top of the frozen KVP rankers. 

## TL;DR 

| | |
|---|---|
| KVP replication | 112 per-head agents retrained at batch 128 on 845 RULER-4K traces (~8% of Apple's data). **Statistically tied with SnapKV** on RULER-4K at 10/25/50% (43.9/64.6/78.2 vs 48.2/64.4/77.9), see §11 |
| Our project | RL allocator (RLOO) that calibrates each head's KVP scores and keeps the global top-B, so each of the 112 heads gets its own token budget. Token eviction only; we did not allocate precision |
| Head split dominates | At 5% memory, RULER-4K goes from 28.3 (KVP's uniform split) to ~70 (69.3 static, 72.0 RL). LongBench at 10%: 93–95% of full cache vs 70% for uniform |
| Importance weights matter | Head weights profiled with the deployed KVP ranker beat SnapKV-profiled weights (significant in 3 of 8 settings for static, 5 of 8 for RL) |
| RL vs static | With matched weights, RL with shared parameters ties the static planner in 7 of 8 settings |
| Input conditioning | Beats static only at the 4K training length (+4.6* / +2.2*); not at 8K/16K or on LongBench. Shuffle and leave-one-task-out tests show it mainly learns task identity |
| Overhead | 0.36–0.42 ms per prompt, ~0.06% of prefill |
| Full confidence intervals | `results/walloc/final_ci.txt` |

Sections 5–7 below are the original replication notes (batch-16 agents, which were under-trained) and our first project plan. 

*Original batch-16 replication plot (superseded by §11):*

![RULER-4K accuracy vs cache budget](results/ruler4k_accuracy.png)

---

## 1. Background in one paragraph

During generation an LLM stores a **key** and a **value** for every past token, in every layer and every KV head (Qwen2.5-7B: 28 layers × 4 KV heads = **112 KV heads**, using GQA with 7 query heads per KV head). This is the KV cache, and it grows with context length. **Eviction** methods keep only some tokens per head.

- **StreamingLLM:** keeps the first 4 tokens ("attention sinks") plus the most recent tokens.
- **SnapKV:** keeps the tokens that the last 64 prompt tokens (which include the question) attend to most.
- **KVP (Apple):** trains one small RL agent per KV head. The agent ranks tokens using only their key, value and position, so it never sees the question ("query-agnostic"). Its reward is how much *future* attention lands on the tokens it keeps. Apple trained with RLOO on offline Q/K/V traces.

## 2. Repo layout

```
scripts/
  eval_ruler.py             RULER-4K eval: full / streaming / snapkv / kvp / random (ours; Apple's repo has no eval script)
  summarize_ruler.py        Average + per-task tables from eval outputs
  make_composites_local.py  Builds the agent config without S3 (Apple's registry tools only work with an S3 bucket)
  diag_rewards.py           Diagnostic: agents vs StreamingLLM vs random on Apple's training reward
  diag_rewards2.py          Diagnostic: adds SnapKV and the oracle ceiling; also compares two agent sets
slurm/
  env.sh                    Shared environment (edit SCRATCH / REPO paths)
  preprocess_array.sh       Q/K/V trace extraction for 13 RULER chunks
  train_layer_array.sh      Train 4 agents of one layer per job (batch 16)
  train_b128.sh             Batch-size test: 2 heads at batch 128
  eval_array.sh             RULER eval, one method per array task
  diag.sh                   Runs the diagnostics
patches/
  flex_attention_kernel_options.patch   Needed on L40S / A40 GPUs (see §4)
results/
  ruler4k_summary.csv, ruler4k_per_task.csv, diag_rewards_oracle.csv, batch_size_test.csv, ruler4k_accuracy.png
docs/
  run_log.md                Every Slurm job we ran, with outcome
  related_work.md           Instructor feedback + how our project differs from RLKV / RateQuant / RDKV
.env.example                Apple repo's .env as we set it
```

## 3. How to reproduce (CARC)

All commands run from the **Apple repo root** (`~/ml-learning-to-evict`). Big files live in scratch and are symlinked into the repo.

```bash
# 0. Get Apple's code + this repo
git clone https://github.com/apple/ml-learning-to-evict.git ~/ml-learning-to-evict
git clone <this repo> ~/kvp-team
cp ~/kvp-team/scripts/*.py ~/ml-learning-to-evict/scripts/
cp -r ~/kvp-team/slurm ~/ml-learning-to-evict/slurm
cp ~/kvp-team/.env.example ~/ml-learning-to-evict/.env          # then edit paths
cd ~/ml-learning-to-evict && git apply ~/kvp-team/patches/flex_attention_kernel_options.patch

# 1. Big-file folders in scratch, linked into the repo
mkdir -p /scratch2/$USER/kvp/{models,data,agents,hf_cache,uv_cache}
ln -s /scratch2/$USER/kvp/models models; ln -s /scratch2/$USER/kvp/data data; ln -s /scratch2/$USER/kvp/agents agents

# 2. Python env (run on a compute node; uv crashes on the login node's thread limit)
#    kagglesdk 0.1.24 is yanked -> pin newer versions, otherwise `tune` fails to import
uv add "kagglesdk>=0.1.37; python_version >= '3.11'" "kagglehub>=1.0.2; python_version >= '3.11'"
uv run tune download Qwen/Qwen2.5-7B-Instruct --output-dir models/Qwen2.5-7B-Instruct

# 3. Traces (13 chunks of 100 = one per RULER task, 845 samples, ~760 GB)
sbatch --array=0-12 slurm/preprocess_array.sh
#    then remove split entries whose sample folder doesn't exist:
cd data/gqa_safetensors/simonjegou_ruler/Qwen2.5-7B-Instruct/temperature_0.00
cp train.txt train_full.txt; cp val.txt val_full.txt
for f in train val; do while read s; do [ -d "$s" ] && echo "$s"; done < ${f}_full.txt > ${f}.txt; done   # 801 train / 44 val
cd -

# 4. Train 112 agents (batch 16, 4,000 steps, ~1-1.4 h per agent)
sbatch --array=0-27%8 slurm/train_layer_array.sh

# 5. Agent config + eval
uv run python scripts/make_composites_local.py ruler845_v1
sbatch --array=0-4 slurm/eval_array.sh
uv run python scripts/summarize_ruler.py results
```

## 4. What we changed vs Apple's setup (and why)

| Change | Why |
|---|---|
| **Batch 16** instead of 128 (`loader.train.batch_size=16`), `compile_agent=False` | Apple used 8 GPUs; batch 32 ran out of memory on one GPU (OOM at step 1029). **This turned out to be the cause of the weak agents** (see §6) |
| 845 training samples (13 of 100 RULER-4K chunks, one per task) | Storage and time. Each sample is ~0.9 GB of Q/K/V traces |
| `PYTORCH_ALLOC_CONF=expandable_segments:True` | Reduces memory fragmentation OOMs |
| `make_composites_local.py` | Apple's `agent_registry.py` / `assignment_generator.py` require an S3 bucket. Ours points each agent at its local `best_ckpt.pth` |
| `eval_ruler.py` | Apple's public repo has no evaluation script, only a demo notebook. Ours reuses their `KVCompressor` + `generate_with_compression` |
| **flex-attention patch** (`kernel_options` BLOCK 64, 1 stage) | The default kernel needs 112 KB of shared memory. L40S/A40 have ~99 KB, which gives "No valid triton configs … out of resource". Only affects speed, not results |
| GPUs `--constraint=a40\|a100\|l40s` | The default partition can give P100s (sm_60, unsupported, too small) |

Messages like "storage failed / Upload … failed" with an `s3_utils.py` traceback at the end of training logs are **harmless**. That's the S3 upload, and agents are saved locally.

## 5. Results: RULER-4K

**Eval protocol** (`scripts/eval_ruler.py`):
- **Data:** 20 held-out examples per task × 13 tasks = 260. Every sample used for training is excluded.
- **Compression:** the prompt (context + question) is prefilled, then the cache is compressed **once**, as in Apple's demo. Each KV head keeps `ratio × prompt_len` tokens (uniform budget).
- **KVP setting:** the agents force-keep 4 sinks + 16 recent tokens, as in Apple's notebook.
- **Scoring:** RULER string match. For `qa_*`, any reference answer counts. For other tasks, the score is the fraction of reference answers found. Range 0–100.

| Kept per head | Random | **KVP (ours, batch 16)** | StreamingLLM | SnapKV |
|---|---|---|---|---|
| 10% | 3.8 | **10.6** | 27.7 | 48.2 |
| 25% | 17.7 | **23.2** | 45.8 | 64.4 |
| 50% | 37.1 | **48.5** | 60.7 | 77.9 |

Full cache: **92.8**. Per-task numbers are in `results/ruler4k_per_task.csv`.

**Reading it:**
- **SnapKV winning is expected.** Apple's paper says RULER "heavily favors" question-aware methods like SnapKV and TOVA. KVP's claim is to beat the *question-blind* methods (StreamingLLM, KeyDiff, K-Norm, Random).
- **KVP losing to StreamingLLM means we did not replicate that claim.** §6 explains why.

## 6. Why our KVP is weak: diagnostics

We scored rankings directly on **Apple's own training reward**, using held-out validation traces. The reward is the negative normalized future-attention AUC: **−1 = perfect, lower = worse**. The *oracle* ranks tokens by the attention they actually receive later, so it scores exactly −1.

**Diagnostic 1** (32 agents: layers 0,4,…,27 × 4 heads; 12 traces each):

| | Random | StreamingLLM | KVP | KVP + 4 sinks / 16 recent |
|---|---|---|---|---|
| Mean reward | −34.67 | −10.27 | −9.45 | **−7.79** |

**Diagnostic 2** (16 agents: layers 0, 8, 16, 27; `results/diag_rewards_oracle.csv`):

| | Oracle | SnapKV | KVP + sinks/recent | StreamingLLM |
|---|---|---|---|---|
| Mean reward | −1.00 | −2.68 | **−7.86** | −8.09 |

Our agents are only **slightly better than "keep the most recent tokens"** and far from the ceiling. In layer 0 they are even worse than StreamingLLM for 3 of the 4 heads.

**Batch-size test** (`slurm/train_b128.sh`; `results/batch_size_test.csv`): we retrained the two worst heads at Apple's batch 128. It fits on one 48 GB GPU with `trainer.gumbel_sampling_chunk_size=4`.

| Head | Batch 16 | **Batch 128** | Time at batch 128 |
|---|---|---|---|
| Layer 16, head 1 | −26.75 | **−6.77** | 6h43 |
| Layer 8, head 3 | −8.81 | **−4.06** | 6h44 |

**Conclusion:** KVP's quality depends heavily on large-batch RL. Single-GPU training at batch 16 does not reproduce it, and batch 128 largely fixes it. Retraining all 112 agents would cost **~756 GPU-hours**, so we are not doing it.

## 7. Next: our project

**Goal:** an RL policy that, **for each input**, splits a fixed KV-memory budget across the **112 KV heads**, choosing a token budget and a precision (full / 4-bit / 2-bit) per head. Reward: output KL vs the full cache over several decoding steps. The policy doesn't depend on which method ranks tokens inside a head, so we use **SnapKV / StreamingLLM** as within-head rankers (and our batch-16 KVP as a weak query-agnostic one).

Planned steps:
1. **Head profiling:** how much the output KL changes when one head's cache shrinks.
2. **Fixed allocation baseline** from the profile vs uniform allocation.
3. **Precision modes,** counting quantization scales/zero-points and index overhead in the memory budget.
4. **RL policy** (per input) + the ablations the instructor asked for.

How this differs from RLKV, RateQuant and RDKV is in [`docs/related_work.md`](docs/related_work.md).

## 8. Where the raw outputs live

Raw outputs are on CARC (not in git; too large or regenerable):
- Per-example eval outputs: `~/ml-learning-to-evict/results/ruler_<method>.jsonl`, with the prediction, answer and score for each example.
- Trained agents: `/scratch2/sanjayba/kvp/agents/grouped/ruler845_v1/` (112, batch 16) and `.../ruler845_b128/` (2, batch 128).
- Traces: `/scratch2/sanjayba/kvp/data/gqa_safetensors/...` (~760 GB).

## 9. Per-head budget allocation (same total memory)

How the fixed KV budget is split across the 112 KV heads matters far more than the eviction method alone.
- `scripts/make_allocation.py` builds a greedy split from head-profiling KL curves (`results/profiling/`, `results/profiling_lowr/`).
- `scripts/eval_ruler_alloc.py` evaluates it on the same 260 held-out RULER-4K examples, with SnapKV ranking tokens inside each head.
- Total memory is identical across columns.
- *mean* = average KL per head; *share* = each prompt's KL normalized per prompt (robust to outlier prompts).

| Memory kept | Uniform | Profile (mean) | Profile (share) | Full cache |
|---|---|---|---|---|
| 5% | 21.5 | 12.3 | **52.3** | 92.8 |
| 10% | 49.6 | 59.4 | **85.8** | 92.8 |
| 25% | 64.2 | **92.4** | 91.9 | 92.8 |
| 50% | 77.9 | 92.7 | **93.1** | 92.8 |

Uniform reproduces the earlier SnapKV numbers (64.2 vs 64.4, 77.9 vs 77.9, 49.6 vs 48.2).

**Findings**
- **25-50% memory:** a static allocation (keep ~12 critical heads such as (4,1) and (22,0) uncompressed, squeeze the rest) matches the full cache. This is consistent with "retrieval head" results (DuoAttention, RazorAttention).
- **Tight budgets:** static allocation breaks down: -7 points vs full cache at 10%, -40 at 5%. Which tasks fail varies (at 5%: niah_single_1/2 ~90-95, niah_single_3 and multikey_3 ~0-5).
- **The importance statistic matters:** mean-KL allocation is worse than uniform at 5% (it drops head (22,0) because mean KL is dominated by a few outlier prompts); per-prompt-normalized share works.
- **Next:** an RL policy that picks the per-head budget per input, targeting the 5-10% regime where static allocation leaves 7-40 points on the table.

Files: `allocations/*.json` (the exact splits), `results/alloc/` (25/50%), `results/alloc_lowr/` (5/10%), `slurm/eval_alloc.sh` (set `ALLOC_DIR` to choose the allocation folder), `slurm/profile_lowr.sh` (profiling at 2-50%).

## 10. Learned per-input allocation (model-based RL + planning) beats static allocation

**Method** (`scripts/kv_plan.py`, `slurm/kv_blend.sh`). For each prompt, a small learned **cost model** predicts how much each of the 112 KV heads hurts the output (KL) at each keep level, using the prompt's SnapKV attention statistics. A **greedy knapsack planner** then spends the fixed memory budget on the heads that matter most *for this input*.
- The model's predictions are **shrunk toward a static prior**: log-cost = α·model + (1−α)·average cost table.
- α is chosen per budget on held-out validation KL: α = 0.3 at 5%, α = 0.2 at 10%.
- Course concepts: model-based RL with planning, plus pessimism / shrinkage under limited data coverage (offline RL).

**Why not plain policy gradient?** RLOO and the offline methods (BC, AWR, DPO, pessimistic model-based PG; `scripts/kv_offline_rl.py`) never beat static. Each head's level was picked on its own and then squeezed into the budget, which breaks the coupling between heads. The critic also showed reward hacking, and off-policy evaluation broke down for policies far from the logged data. Planning on a learned cost model keeps that coupling.

**RULER-4K, Qwen2.5-7B-Instruct, 260 held-out examples, SnapKV ranking inside each head, same total KV memory:**

| Memory kept | Uniform | Static: profile-share | Static: shareplan (α=0, same data) | **Ours: blendplan** | Full cache |
|---|---|---|---|---|---|
| 5%  | 21.5 | 52.3 | 63.8 | **66.5** | 92.8 |
| 10% | 49.6 | **85.8** | 83.4 | 85.4 | 92.8 |

**Paired bootstrap tests** (same 260 examples, 5,000 resamples):

| Comparison | Diff | 95% CI |
|---|---|---|
| 5%: ours vs profile-share | +14.3 | [+10.2, +18.6] |
| 5%: ours vs shareplan | +2.8 | [+0.5, +5.2] (p = 0.009) |
| 10%: ours vs shareplan | +2.0 | [−0.5, +4.5] (p = 0.06) |
| 10%: ours vs profile-share | −0.4 | [−3.0, +2.0] (tie) |

**Ablations** (validation, 63 prompts, mean −log KL, higher is better):
- **Raw model (α=1) is worse than static** at both budgets: 3.91 vs 4.47 at 5%, and 6.53 vs 7.07 at 10%. On RULER at 10% it scored 81.8. Shrinkage is what makes the learned model useful.
- **Planning on the true per-head costs (the "oracle") loses to the blend**: 2.80 at 5% and 6.72 at 10%. Head damage is not additive when many heads are shrunk together.

**Takeaway:** when memory is tight (5%), choosing the per-head budget per input is significantly better than any fixed allocation. At 10%, static is already near full cache and the learned method matches it.

Raw outputs: `results/allocation_blend/` (per-example RULER scores and the tuned α). Allocations: `allocations/{blendplan,shareplan}_snapkv_t{0.05,0.1}.json`.
**Policy overhead** (`scripts/time_overhead.py`, one A40, 25 RULER prompts, average 3,957 tokens):

| Per prompt | Time |
|---|---|
| Prefill (reference) | 616 ms |
| Decode | 30.4 ms / token |
| Features (from SnapKV scores, which SnapKV computes anyway) | 0.29 ms |
| Cost model | 0.28 ms |
| Planner (numpy greedy knapsack) | 0.9 ms at 5%, 2.6 ms at 10% |
| **Total** | **1.5 ms (0.2% of prefill) at 5%, 3.1 ms (0.5%) at 10%** |

The plan itself is 112 keep counts (448 bytes), 0.004% of the kept KV cache at 5%. An earlier pandas planner took 5–18 s per prompt; the numpy rewrite gives identical allocations (`scripts/check_plan.py`).

## 11. KVP replication at batch 128 matches SnapKV

Retraining all 112 KVP agents at batch 128 (the batch size in Apple's released config; we first trained at 16 because of host-memory limits) closes the replication gap. RULER-4K, 260 held-out examples:

| Kept | KVP batch 16 | **KVP batch 128** | SnapKV | StreamingLLM |
|---|---|---|---|---|
| 10% | 10.6 | **43.9** | 48.2 | 27.7 |
| 25% | 23.2 | **64.6** | 64.4 | 45.8 |
| 50% | 48.5 | **78.2** | 77.9 | 60.7 |

Paired bootstrap (KVP − SnapKV, same 260 examples): 10% −4.4 [−9.5, +1.1]; 25% +0.2 [−4.6, +5.2]; 50% +0.3 [−4.9, +5.4]. **Statistically tied at all three budgets.** The two methods often win on different examples (at 10%, KVP is better on 42 and worse on 70).

We trained on 845 RULER-4K traces, about 8% of the paper's data (~6,000 RULER-4K + ~4,500 OASST2), with the same 4,000 steps per agent.

Files: `results/kvp_b128/` (per-example scores), `configs/ruler845_b128.yaml` (composite agent config; paths point to CARC).

## 12. Handoff: where things are (for the RL allocator work)

| What | Where (CARC) |
|---|---|
| KVP batch-128 agents (112 heads, `best_ckpt.pth` each) | `~sanjayba/ml-learning-to-evict/agents/grouped/ruler845_b128/layer_*/kv_head_*/<run>/` |
| Composite config for evaluation | `configs/ruler845_b128.yaml` (also in `~sanjayba/ml-learning-to-evict/config_composites/`) |
| Training traces (845 samples) | `/scratch2/sanjayba/kvp/data/gqa_safetensors` |
| Per-head cost tables (312 train + 65 val prompts, SnapKV ranking) | `~sanjayba/kvp-team/rl_runs/plan/costs_{train,val}_shard*.pt` |
| Cost model, tuned alpha, blend/share allocations | `~sanjayba/kvp-team/rl_runs/plan/` |
| Evaluate any allocation JSON on RULER | `scripts/eval_ruler_alloc.py` + `slurm/eval_alloc.sh` (`ALLOC_DIR=...`) |
| Evaluate KVP | `scripts/eval_ruler.py --method kvp --composite configs/ruler845_b128.yaml` |

Next for the RL part (milestone plan):
1. Add KVP as an in-head scorer in `eval_ruler_alloc.py` (currently `snapkv` / `streaming` only).
2. Build the direct KVP-based allocator: joint over heads, budget-feasible output, frozen KVP scorers.
3. Compare: uniform, fixed learned split, cost-model + knapsack planner, direct allocator; same budget and data.
4. Generalization: leave-one-task-out, 8K/16K RULER, LongBench.

## 13. Does per-input allocation hold with KVP ranking, and on unseen tasks?

### 13a. KVP picking the tokens inside each head
Same allocations as section 10 (tuned on SnapKV costs), re-scored with the batch-128 KVP agents choosing *which* tokens each head keeps (`scripts/eval_ruler_alloc.py --scorer kvp --composite configs/ruler845_b128.yaml`). RULER-4K, 260 examples:

| Memory | Uniform | Profile-share | Shareplan (fixed split) | Blendplan (per-input) |
|---|---|---|---|---|
| 5% | 29.1 | 65.7 | **68.3** | 67.8 |
| 10% | 43.7 | 77.8 | 76.6 | **78.8** |

Per-input − fixed split (paired bootstrap, 95% CI):

| Token ranking | 5% | 10% |
|---|---|---|
| SnapKV (section 10) | **+2.8** [+0.5, +5.2] | +2.0 [−0.5, +4.5] |
| KVP | −0.5 [−2.1, +1.2] | **+2.2** [+0.5, +4.3] |

Per-input allocation is never significantly worse than the fixed split and is significantly better in 2 of 4 settings, without retuning for KVP. The uniform 10% KVP run (43.7) reproduces KVP's own score (43.9), which validates the KVP scorer path.

### 13b. Leave-one-task-out: per-input allocation does NOT generalize to unseen task types
`scripts/kv_loto.py`: for each of the 13 RULER tasks, the cost model and static prior are trained **without** that task and used only on it.

| Memory | Fixed split (unseen task) | Per-input (unseen task) | Per-input − fixed | Per-input: unseen vs seen tasks |
|---|---|---|---|---|
| 5% | 65.2 | 62.1 | −3.0 [−6.5, +0.5] | **−4.4** [−7.7, −1.2] |
| 10% | 81.5 | 81.6 | +0.1 [−1.7, +2.0] | **−3.7** [−6.2, −1.5] |

Validation KL agrees: per-input − fixed = −0.49 ± 0.25 (5%), −0.19 ± 0.16 (10%) on unseen tasks. One task (niah_multikey_2) drives much of the 5% loss.

**Interpretation.** Trained on 312 prompts from 12 task types, the cost model learns to recognize task types rather than general input features. The static part transfers fine; the per-input part does not. α (0.3 / 0.2) was tuned on seen tasks, so it over-trusts the model on unseen ones.

**For the direct allocator (next phase):**
1. Evaluate it leave-one-task-out from the start (`kv_loto.py` shows the protocol).
2. Train on more varied inputs than RULER (e.g. OASST2, LongBench).
3. Add a safeguard for unfamiliar inputs, e.g. an ensemble whose disagreement pushes the allocation back to the static split (uncertainty-gated α; planned next).

Files: `results/allocation_kvp/`, `results/loto/` (per-example scores, `loto.log`, validation JSONs).

## 10. Final results (Nov 2026)
RL allocator vs static splits at 4K/8K/16K, feature-shuffle and leave-one-task-out controls, and the
**corrected offline-RL table** (indexing bug fixed): see [`docs/final_results.md`](docs/final_results.md).
