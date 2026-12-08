<div align="center">

# ALSO: Adversarial Online Strategy Optimization for Social Agents

**ICML 2026**

Xiang Li<sup>1</sup>, Liping Yi<sup>1</sup>, Mingze Kong<sup>2</sup>, Ming Zhang<sup>3</sup>, Zhongxiang Dai<sup>2</sup>, Qinghua Hu<sup>1</sup>

<sup>1</sup>Tianjin University &nbsp;&nbsp;
<sup>2</sup>The Chinese University of Hong Kong, Shenzhen &nbsp;&nbsp;
<sup>3</sup>East China Normal University

<img src="docs/static/images/framework.png" alt="ALSO framework overview" width="900">

[![arXiv](https://img.shields.io/badge/arXiv-2605.15768-b31b1b.svg)](https://arxiv.org/abs/2605.15768)
[![Hugging Face Paper](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Paper-yellow)](https://huggingface.co/papers/2605.15768)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Project%20Space-blue)](https://huggingface.co/spaces/babylonehy/ALSO)
[![Interactive Demo](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Interactive%20Demo-orange)](https://huggingface.co/spaces/babylonehy/ALSO-demo)
[![ICML 2026](https://img.shields.io/badge/ICML-2026-4b44ce.svg)](https://arxiv.org/abs/2605.15768)

[[Project Page](https://babylonehy.github.io/ALSO/)]
[[HF Paper](https://huggingface.co/papers/2605.15768)]
[[Paper PDF](https://arxiv.org/pdf/2605.15768)]
[[arXiv](https://arxiv.org/abs/2605.15768)]
[[Interactive Demo](https://huggingface.co/spaces/babylonehy/ALSO-demo)]
[[Code](https://github.com/Babylonehy/ALSO)]

</div>

## News

- **May 2026**: ALSO is accepted to ICML 2026.

## Overview

**ALSO** is a **general, training-free framework for dynamic online strategy adaptation in autonomous LLM agents** operating in non-stationary environments. Whether an agent is coding, browsing the web, calling tools, negotiating, or interacting with other agents, real-world environments shift mid-episode—causing static system prompts and offline fine-tuning to stall or fail.

We evaluate ALSO on multi-agent social simulation (**Sotopia**) as a challenging non-stationary testbed with evolving contexts and strategically adapting opponents, and also provide a lightweight, Sotopia-free adapter ([`also_adapter.py`](also_adapter.py)) and notebook ([`notebooks/also_quickstart.ipynb`](notebooks/also_quickstart.ipynb)) so you can plug ALSO into **any** agent loop in ~20 lines of Python.

ALSO formulates turn-level strategy adaptation as an adversarial bandit problem. At each dialogue turn, the system selects a persona-strategy arm, injects the selected social strategy into the agent prompt, observes reward feedback from the interaction, and updates a lightweight neural surrogate for sample-efficient online adaptation. No model weights are fine-tuned.

This repository contains the Sotopia-based implementation used for the paper experiments, including the main ALSO runner, strategy spaces, bandit baselines, evaluation scripts, and focused regression tests.

## Highlights

- **Online adaptation**: adapts within a single multi-turn interaction instead of relying on offline retraining.
- **Adversarial bandit formulation**: does not assume a stationary or cooperative opponent.
- **Strategy injection**: optimizes high-level behavioral strategies at prompt time without fine-tuning LLMs.
- **Neural reward surrogate**: predicts per-arm rewards from interaction context to reduce exploration cost.
- **Sotopia evaluation**: supports all/hard scenario splits, bilateral optimization, static baselines, and evolutionary prompt-optimization baselines.

## Results Snapshot

The project page reports that ALSO is best or near-best across Sotopia-All and Sotopia-Hard in the bilateral optimization setting. The table below shows the Overall score summary.

| Model | Split | Original | Instinct | OPRO | EvoPrompt | ALSO |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3.2 | Sotopia-All | 3.619 | 3.851 | 3.787 | 3.737 | **3.889** |
| DeepSeek-V3.2 | Sotopia-Hard | 3.025 | 3.427 | 3.344 | 3.292 | **3.527** |

See the [project page](https://babylonehy.github.io/ALSO/) for additional ablations, strategy drift analysis, heterogeneous model pairing, and case studies.

## Use ALSO with Any Agent (20 Lines, No Sotopia Required)

Want dynamic test-time strategy adaptation in a **coding, web, tool-use, RAG, or multi-agent** loop? Use the standalone [`also_adapter.py`](also_adapter.py) module (only requires `numpy` and `torch`; works with any LLM):

```python
from also_adapter import ALSOAgentAdapter

strategies = [
    "Decompose the task into minimal verifiable steps before acting.",
    "Challenge current assumptions and test an alternative hypothesis.",
    "Gather missing environment observations before committing to an action.",
    "Optimize for fast recovery and fallback options if a tool call fails.",
]

adapter = ALSOAgentAdapter(strategies=strategies, eta=1.5, decay=0.85)

for step in range(10):
    obs = env.observe()
    choice = adapter.select(context=obs)          # adversarial neural bandit
    action = my_llm_agent(obs, strategy=choice.strategy)
    reward = env.step(action)                     # scalar reward in [0, 1]
    adapter.update(choice, reward=reward, context=obs)
```

See [`notebooks/also_quickstart.ipynb`](notebooks/also_quickstart.ipynb) for runnable cross-domain examples (debugging agent, tool-use recovery agent, and dynamic negotiation) and try the [interactive Gradio demo](https://huggingface.co/spaces/babylonehy/ALSO-demo).

## Repository Layout

```text
.
├── sotopia/                                  # Sotopia package code
├── tests/                                    # Upstream Sotopia tests
└── experiments/also/                       # ALSO paper artifact
    ├── core/                                 # Bandits, strategy spaces, dynamic envs, evaluators
    ├── conf/main_experiments/                # Tmuxinator configs for smoke and paper runs
    ├── generated_strategies/                 # Small strategy pools used by the strategy loader
    ├── scripts/generate_strategy_cache.py    # Strategy embedding cache generation
    ├── tests/                                # Focused artifact tests
    ├── calculate_cost.py
    ├── evaluate_by_tag.py
    └── run_bandit_simulation_context.py
```

Generated runtime artifacts are intentionally excluded from git:

- `experiments/also/outputs/`
- `experiments/also/cache/`
- `experiments/also/results/`
- embedding caches, figures, spreadsheets, and historical intermediate datasets

## Installation

### 1. Create the Python environment

Use Python 3.10-3.12 and `uv`.

```bash
git clone https://github.com/Babylonehy/ALSO.git
cd ALSO

uv sync --extra api --extra test --extra paper
```

### 2. Install Sotopia data

Run the installer from the repository root and select **Sotopia-π Dataset** when prompted to load published data.

```bash
uv run sotopia install
```

For an existing Redis Stack installation, [download the public Sotopia-π snapshot (`dump.rdb`)](https://huggingface.co/datasets/cmu-lti/sotopia-pi/resolve/main/dump.rdb) and follow the [Sotopia-π Redis setup guide](https://github.com/sotopia-lab/sotopia-pi/tree/main/data_generate#setting-up-redis-database) to load it into your own Redis instance. Set `REDIS_OM_URL` to that instance if it uses a different address or requires authentication.

The Hard and All split IDs come from [Sotopia's `env_ids.txt`](https://github.com/sotopia-lab/sotopia-rl/blob/main/data/env_ids.txt). Save this file at `data/env_ids.txt` in the ALSO repository root.

```bash
mkdir -p data
curl -fL https://raw.githubusercontent.com/sotopia-lab/sotopia-rl/main/data/env_ids.txt \
  -o data/env_ids.txt
```

### 3. Create your local `.env`

Copy the template and edit the values for your machine:

```bash
cp .env.example .env
```

At minimum, set the model-provider keys you plan to use:

```bash
OPENROUTER_API_KEY=replace_with_your_openrouter_key
OPENAI_API_KEY=replace_with_your_openai_key_if_using_openai_models
```

If you use a remote or password-protected Redis service, also set `REDIS_OM_URL` in `.env`. Keep `.env` private; it is ignored by git.

### 4. Verify the database service

ALSO needs the Sotopia Redis database for scenario, agent, and episode records. If `uv run sotopia install` created the Docker service successfully, `redis-stack` should be running on port `6379`.

```bash
docker ps | grep redis-stack
docker exec redis-stack redis-cli ping
```

Expected output:

```text
PONG
```

If the container exists but is stopped, restart it:

```bash
docker start redis-stack
```

For a new local Docker setup, you can select the public snapshot directly:

```bash
uv run sotopia install \
  --use-docker \
  --load-database \
  --load-sotopia-pi-data \
  --redis-data-path "$(pwd)"
```

Then verify that Sotopia can query the loaded data:

```bash
uv run python - <<'PY'
from dotenv import load_dotenv

load_dotenv()

from sotopia.database import AgentProfile, EnvironmentProfile
from sotopia.database.env_agent_combo_storage import EnvAgentComboStorage

print("agents:", len(list(AgentProfile.all_pks())))
print("environments:", len(list(EnvironmentProfile.all_pks())))
print("env_agent_combos:", len(list(EnvAgentComboStorage.all_pks())))
PY
```

If Redis is remote or password-protected, set `REDIS_OM_URL` in `.env` before running Python scripts:

```bash
REDIS_OM_URL=redis://default:password@host:6379
```

If local proxy variables should not be used for API calls:

```bash
unset ALL_PROXY all_proxy
```

### 5. Optional: install tmuxinator

The repository includes tmuxinator launchers for several experiment variants. The Table 2 rerun commands use the Python runner directly.

```bash
sudo apt install tmuxinator
```

## Quick Start

Run a one-scenario, two-turn smoke test from the repository root:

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

Expected output:

```text
experiments/also/outputs/smoke_test.json
```

## Experiments

### 1. Precompute strategy embeddings

Full paper runs use strategy mode with the V3 strategy space. Generate the cache once before launching batch experiments:

```bash
cd experiments/also

uv run python scripts/generate_strategy_cache.py \
  --subset hard \
  --strategy-version v3 \
  --cache-dir cache/strategy_embeddings_v3_slim \
  --skip-existing
```

### 2. Rerun the Table 2 Sotopia-Hard experiments

The [Sotopia-Hard rerun guide](experiments/also/README.md#table-2-on-sotopia-hard) gives direct commands for **ALSO** and **Vanilla** with DeepSeek-V3.2 dialogue agents and GPT-4o final evaluation. It documents the released surrogate settings, how `--eta 10` relates to the appendix, and how the runner finds the scenario–character pairs.

### 3. Run other baselines

| Method | Config |
| --- | --- |
| OPRO | `experiments/also/conf/main_experiments/opro_v3.yml` |
| EvoPrompt | `experiments/also/conf/main_experiments/evoprompt_v3.yml` |
| PromptBreeder | `experiments/also/conf/main_experiments/promptbreeder_v3.yml` |
| Neural UCB | `experiments/also/conf/main_experiments/neural_ucb_no_ctx_v3.yml` |

Example:

```bash
tmuxinator start \
  -p experiments/also/conf/main_experiments/opro_v3.yml \
  project_root=$(pwd) \
  batch=40
```

### 4. Run a smaller Hard subset

To run one stored character pairing per Hard scenario, change `--subset hard` to `--subset hard_small` in the [direct ALSO command](experiments/also/README.md#table-2-on-sotopia-hard) and use a separate `--tag`. See [Quick Start](#quick-start) for a one-episode smoke test.

## Evaluation

List available experiment tags:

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

See [Interpreting the Hard uncertainty values](experiments/also/README.md#interpreting-the-hard-uncertainty-values) before using the Hard summary's SE column.

Compare multiple runs and export tables:

```bash
uv run python evaluate_by_tag.py \
  --tags tag_a tag_b tag_c \
  --output results/comparison.csv \
  --output-xlsx results/comparison.xlsx \
  --export-csv results/tables \
  --save-all
```

## Testing

Run focused artifact tests:

```bash
uv run pytest experiments/also/tests -q
```

Check retained entrypoints:

```bash
uv run python -m py_compile \
  experiments/also/run_bandit_simulation_context.py \
  experiments/also/evaluate_by_tag.py \
  experiments/also/calculate_cost.py \
  experiments/also/scripts/generate_strategy_cache.py
```

## Acknowledgements

The experiment environment is built on the Sotopia social simulation framework. The project-page style follows common academic project-page conventions and links to the public ALSO page for figures, ablations, and qualitative examples.

## Citation

If you find ALSO useful for your research on adaptive LLM agents, online learning, or multi-agent systems, please cite:

```bibtex
@inproceedings{li2026also,
  title     = {ALSO: Adversarial Online Strategy Optimization for Social Agents},
  author    = {Li, Xiang and Yi, Liping and Kong, Mingze and Zhang, Ming and Dai, Zhongxiang and Hu, Qinghua},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026},
  eprint    = {2605.15768},
  archivePrefix = {arXiv}
}
```
