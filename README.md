# COGEN — Competence-Guided Generation of Multi-Agent Collaboration Graphs

Official code for the AAMAS 2027 paper *COGEN: Competence-Guided Generation of Multi-Agent
Collaboration Graphs*. It contains the source needed to reproduce the MMLU, MMLU-Pro, GSM8K,
HumanEval, AQuA, and MATH experiments.

The appendix of the paper is provided in [`appendix.pdf`](appendix.pdf).

## Layout
- `mas_framework/` : multi-agent execution framework (agents, graph, GNN, LLM interface, prompts, tools)
- `experiment/`    : COGEN pipeline (reliable pool construction, trace-signal extraction, competence-guided weighting, training, evaluation)
- `datasets/`      : dataset loaders and the task splits used in the paper

## Setup
1. Python 3.10; `pip install -r requirements.txt`
2. Copy `template.env` to `.env` and fill in your OpenAI-compatible API base URL / key
   (any served small instruct model) and, optionally, a local sentence-transformer path.
3. Run `python datasets/MMLU/download.py` to download the MMLU data.

## Pipeline (worked example: MMLU)

The full COGEN pipeline is eight stages. The commands below are run from
`experiment/mmlu/`; `PY=python` is the project interpreter and
`RUN=llm-qwen3-8b-mindie__decision-finalrefer__agents-analyzeagent__rounds-3` is the
run tag. MMLU-specific hyperparameters (appendix Table 2): `beta_node=0.4`,
`beta_edge=2.0`, `n_keep=9`; shared: `lambda=0.5`, `alpha=0.2`, `kappa=2`, `T=1`.

**Stage 1 — Reliable graph pool construction** (paper Algorithm 1). For each query,
sample teams from the role prior, execute `plan -> solve -> verify` graphs `k=3` times,
keep the majority answer, and score/weight each graph `w(G)=exp(score(G)/T)`.
```
$PY ../role_aware_pool.py --dataset mmlu \
  --llm_name Qwen3-8B-Mindie --agent_names AnalyzeAgent --decision_method FinalRefer \
  --num_rounds 3 --temporal_mode spatial --include_self_memory --final_history_mode full \
  --split_name base_and_finetune --timestamp roleaware-pool \
  --planner_mode llm --planner_granularity task_role_prior --planner_concurrency 4 \
  --config_source original_all --configs_per_task 0 \
  --config_policy_cycle llm_type_biased_sample \
  --role_prior_mix_eps 0.15 --role_prior_min_prob 0.03 \
  --execution_repeats 3 --correctness_policy majority --min_correct_count 2 \
  --structured_agent_out --execution_concurrency 128 \
  --trace_output_dir ../PreferencePool_mmlu/role_aware/$RUN/roleaware-pool/traces
```
Let `POOL=../PreferencePool_mmlu/role_aware/$RUN/roleaware-pool` for the next stages.

**Stage 2 — Communication-cost thresholds** (per-graph cost buckets used by export).
```
$PY ../build_communication_cost_thresholds.py --dataset mmlu --pool_dir $POOL \
  --output_json output/communication_thresholds.json \
  --num_rounds 3 --temporal_mode spatial --final_history_mode full --include_self_memory
```

**Stage 3 — Weighted SFT coreset export** (reliability-diverse selection, `n_keep=9`).
```
$PY ../export_role_aware_sft.py --domain mmlu --pool_dir $POOL \
  --output_dir ../FinetuneData_mmlu/${RUN}__roleaware/roleaware \
  --selection_strategy reliable_diverse_coreset \
  --reliable_diverse_min_correct_count 2 --reliable_diverse_soft_sft_weight \
  --max_graphs_per_task 9 --budget_label_mode communication \
  --communication_cost_thresholds output/communication_thresholds.json \
  --timestamp roleaware
```

**Stage 4 — Trace-signal extraction** (offline role signals `z_cap`, `z_coop`, `s(r)`).
```
$PY ../extract_trace_signals.py --run_dir $POOL --answer_mode choice
```

**Stage 5 — Competence-based role-weight profile** (node weight `w_node=1+beta_node*max(0,z)`).
```
$PY ../analysis/dryrun_role_weight.py --signals_dir $POOL/trace_signals \
  --skip_gradient --domain mmlu --role_weight_coop_lambda 0.5 \
  --dump_profile role_weight_profiles/mmlu_profile.json
```

**Stage 6 — Per-role standalone reliability** `s(r)` (drives the edge-utility weight `w_edge`).
```
$PY ../analysis/dump_role_strength.py --signals_dir $POOL/trace_signals \
  --out role_strength_mmlu.json
```

**Stage 7 — Competence-weighted generator training** (paper Algorithm 2).
```
$PY ../finetune.py --domain mmlu --llm_name Qwen3-8B-Mindie \
  --decision_method FinalRefer --agent_names AnalyzeAgent \
  --num_rounds 3 --temporal_mode spatial --final_history_mode full --include_self_memory \
  --stage3_init random --sft_mode weighted \
  --reuse_finetune_data_dir ../FinetuneData_mmlu/${RUN}__roleaware/roleaware \
  --batch_size 8 --seed 42 --graph_loss_type paper_nll --graph_loss_alpha 0.2 \
  --finetune_epochs 100 --finetune_lr 5e-5 \
  --sft_prior_alignment --sft_prior_weight_power 2.0 \
  --role_weight_profile role_weight_profiles/mmlu_profile.json \
  --role_weight_node_variant blend --role_weight_coop_lambda 0.5 \
  --role_weight_beta_node 0.4 --role_weight_upweight_only --role_weight_norm none \
  --edge_util_loss_weight 2.0 --edge_util_strength_path role_strength_mmlu.json \
  --output_timestamp cogen
```

**Stage 8 — Evaluation** (paper Algorithm 3: autoregressively generate the graph, execute, aggregate).
```
$PY evaluate_mmlu.py \
  --model_path output/efficiency_finetuned_model__..._cogen \
  --limit_questions 153 --llm_name Qwen3-8B-Mindie \
  --decision_method FinalRefer --num_rounds 3 \
  --temporal_mode spatial --final_history_mode last --include_self_memory
```

The other datasets follow the same eight stages (run from their own `experiment/<dataset>/`
directory); only the per-dataset hyperparameters and `--answer_mode` differ
(`math`/`numeric` for GSM8K/MATH, `code` for HumanEval, `choice` for AQuA). Default
argument values in every script are already set to the paper's mainline configuration,
so the flags above that merely restate a default can be omitted.
