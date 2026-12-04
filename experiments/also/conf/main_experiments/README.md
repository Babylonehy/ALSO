# Main Experiment Configs

These tmuxinator configs launch experiment variants with the V3 strategy space. For the DeepSeek-V3.2 Table 2 rerun, use the [direct ALSO and Vanilla commands](../../README.md#table-2-on-sotopia-hard).

Run configs from the repository root and pass `project_root=$(pwd)` so the commands do not depend on machine-specific paths:

```bash
tmuxinator start \
  -p experiments/also/conf/main_experiments/smoke_test.yml \
  project_root=$(pwd)
```

## Configs

| Purpose | Config | Notes |
| --- | --- | --- |
| Smoke test | `smoke_test.yml` | One hard scenario, two turns, no database push by default. |
| Baseline | `baseline_v3.yml` | No optimization, strategy V3. |
| ALSO / adversarial | `adversarial_v3_hard.yml` | Qwen 2.5-72B-Instruct dialogue with P1-only, P2-only, and bilateral optimization. |
| OPRO | `opro_v3.yml` | OPRO prompt optimization baseline. |
| EvoPrompt | `evoprompt_v3.yml` | Evolutionary prompt baseline. |
| PromptBreeder | `promptbreeder_v3.yml` | PromptBreeder baseline. |
| Neural UCB | `neural_ucb_no_ctx_v3.yml` | Neural UCB baseline without context embedding. |

## Common Parameters

The Qwen Hard config currently names the commented `deepseek_v32` window as its startup target. Set `startup_window` to `qwen25_72b` in your local copy before launching it.

```bash
tmuxinator start \
  -p experiments/also/conf/main_experiments/adversarial_v3_hard.yml \
  project_root=$(pwd) \
  gpu=0 \
  batch=40 \
  eta=0.5
```

The Qwen Hard launcher uses the following defaults:

- `subset`: `hard`
- `max-turns`: `20`
- `strategy-version`: `v3`
- `selection-mode`: `strategy`
- `batch`: `40` unless overridden
- `eta`: `0.5` unless overridden

Generated outputs, caches, and figures are intentionally ignored by git. See the [experiment guide](../../README.md) for setup and evaluation.
