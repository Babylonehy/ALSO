# ALSO Paper Artifact

This directory contains the cleaned experiment code for ALSO: Adversarial Online Strategy Optimization for Social Agents. It keeps the main paper reproduction path: runner, bandit/env/evaluator code, strategy definitions, main tmuxinator configs, cache generation, evaluation, and focused tests.

Generated runs, caches, embeddings, figures, spreadsheets, rebuttal-only analysis, and one-off maintenance scripts were excluded from the public artifact. Historical data was backed up externally before this cleanup.

## Layout

```text
experiments/also/
├── core/                         # Bandit algorithms, dynamic environments, evaluators
├── conf/main_experiments/         # Main paper and smoke-test tmuxinator configs
├── generated_strategies/          # Small generated strategy pools used by strategy_loader
├── scripts/generate_strategy_cache.py
├── tests/                        # Focused regression tests for this artifact
├── calculate_cost.py
├── evaluate_by_tag.py
└── run_bandit_simulation_context.py
```

Main entrypoints:

- `run_bandit_simulation_context.py`: run single-scenario or batch simulations.
- `evaluate_by_tag.py`: summarize experiments from the Sotopia database or local output directories.
- `scripts/generate_strategy_cache.py`: precompute strategy embeddings for paper-scale strategy runs.

## Setup

Install from the repository root:

```bash
uv sync --extra api --extra test --extra paper
```

Follow the [Sotopia data setup](../../README.md#2-install-sotopia-data) to load the public Redis snapshot and save Sotopia's `env_ids.txt` at `data/env_ids.txt`. Use the same loaded Redis snapshot for all methods in a comparison.

Configure model provider credentials in `.env` or your shell:

```bash
export OPENROUTER_API_KEY=your_key
export OPENAI_API_KEY=your_key_if_using_openai_models
```

For tmux-based configs, install `tmuxinator` separately:

```bash
sudo apt install tmuxinator
```

If proxy variables should not be used for API calls:

```bash
unset ALL_PROXY all_proxy
```

## Smoke Test

From the repository root:

```bash
tmuxinator start \
  -p experiments/also/conf/main_experiments/smoke_test.yml \
  project_root=$(pwd)
```

Equivalent direct command:

```bash
cd experiments/also

uv run python run_bandit_simulation_context.py \
  --batch \
  --subset hard \
  --max-episodes 1 \
  --batch-size 1 \
  --selection-mode strategy \
  --strategy-version v3 \
  --model openrouter/openai/gpt-4o-mini \
  --env-model openrouter/openai/gpt-4o-mini \
  --reward-eval-model openrouter/openai/gpt-4o-mini \
  --bandit-type adversarial \
  --optimize both \
  --max-turns 2 \
  --tag smoke_test \
  --output outputs/smoke_test.json
```

The command creates `outputs/smoke_test.json`. If `--push-to-db` is added, completed episodes can also be evaluated with `evaluate_by_tag.py`.

## Table 2 on Sotopia-Hard

The [paper's experimental setting](https://arxiv.org/html/2605.15768v2#S5.SS1) uses DeepSeek-V3.2 for both dialogue agents and GPT-4o for final evaluation. In the public runner, `--optimize none` runs Vanilla without strategy injections or a turn-level LLM reward evaluator. `--optimize both` runs ALSO with separate optimizers for the two agents and DeepSeek-V3.2 providing turn-level rewards.

Appendix C.5 reports `eta=10` and a width-512 GELU MLP with pre-layer normalization. The released runner uses two width-100 GELU hidden layers at `--depth 2`, with a scalar reward output and layer normalization disabled. The [Qwen Hard tmuxinator example](conf/main_experiments/adversarial_v3_hard.yml) defaults to `eta=0.5`. The commands below use the released surrogate and the appendix's `eta=10` for ALSO. The original `run_config.json` and episode logs would be needed to confirm the exact Table 2 run settings and completed episode counts. [Appendix C.5](https://arxiv.org/pdf/2605.15768#page=18) · [Runner configuration](run_bandit_simulation_context.py#L1068-L1154) · [Surrogate defaults](core/bandits/base_bandit.py#L24-L37)

Use Bash or Zsh and run from the repository root after [setting up the Sotopia data](../../README.md#2-install-sotopia-data) and configuring `OPENROUTER_API_KEY`.

```bash
cd experiments/also

common=(
  --batch --subset hard --batch-size 40 --max-turns 20
  --selection-mode strategy --strategy-version v3
  --model openrouter/deepseek/deepseek-v3.2
  --env-model openrouter/openai/gpt-4o
  --bandit-type adversarial --push-to-db
)

# Vanilla
uv run python run_bandit_simulation_context.py "${common[@]}" \
  --optimize none --tag table2_vanilla_hard

# ALSO
uv run python run_bandit_simulation_context.py "${common[@]}" \
  --optimize both --eta 10 --depth 2 --no-mask-unselected-scores \
  --reward-eval-model openrouter/deepseek/deepseek-v3.2 \
  --context-embedding --embedding-model qwen/qwen3-embedding-8b \
  --context-embedding-dim 4096 \
  --strategy-cache-dir cache/strategy_embeddings_v3_slim \
  --tag table2_also_hard
```

Use fresh tags when repeating a run so evaluation selects the intended episode logs. To precompute strategy embeddings before a full ALSO run, follow [the cache setup](../../README.md#1-precompute-strategy-embeddings). For other baselines and launcher variants, see the [tmuxinator configs](conf/main_experiments/README.md).

### Scenario and character pairings

`--subset hard` loads the 14 Sotopia-Hard scenario IDs and uses every matching `EnvAgentComboStorage` record in Redis. Each record supplies the ordered pair of character IDs. Five stored pairings per scenario give 70 scheduled episodes per method. The actual number of scored episodes depends on the loaded snapshot and successful evaluations. `--batch-size 40` controls concurrency. `--subset hard_small` selects only the first stored pairing per scenario, sorted by pairing ID. [Original Sotopia benchmark](https://arxiv.org/abs/2310.11667) · [Pairing loader](run_bandit_simulation_context.py#L1397-L1446)

## Evaluation

List experiment tags:

```bash
cd experiments/also
uv run python evaluate_by_tag.py --list-tags
```

Evaluate one run:

```bash
uv run python evaluate_by_tag.py \
  --tag table2_also_hard \
  --eval-set hard
```

Compare the two Hard runs:

```bash
uv run python evaluate_by_tag.py \
  --tags table2_also_hard table2_vanilla_hard \
  --eval-set hard \
  --output results/comparison.csv \
  --output-xlsx results/comparison.xlsx \
  --export-csv results/tables \
  --save-all
```

### Interpreting the Hard uncertainty values

The public evaluator collects one terminal score per role per episode. It computes per-role standard errors as `std / sqrt(N)`. The Hard summary export uses `sqrt(sd_p1² + sd_p2²) / (2N)`, where `N` is the number of episodes. The published export would be needed to establish whether this code path produced the Table 2 error bars. To compute an episode-level standard error for a new run, average the two terminal role scores within each episode, then compute `sample_std / sqrt(N)` across those episode means. [Per-role statistics](evaluate_by_tag.py#L221-L308) · [Hard summary export](evaluate_by_tag.py#L1343-L1406)

## Generated Artifacts

The cleaned artifact does not include generated data. These paths are created or regenerated as needed and should remain uncommitted:

- `outputs/`: local experiment outputs and logs.
- `cache/`: strategy embedding caches.
- `results/`: evaluation exports.
- `embeddings*/`, `paraphrased*/`, and other historical intermediate datasets.
