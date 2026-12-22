# Reproduce the experiments

Run these commands from the repository root. Each entry point supports `--help`.

| Task | Command |
| --- | --- |
| Fine-tune ResNet-50 | `python -m experiments.finetune` |
| Check train and validation overlap | `python -m experiments.audit` |
| Score tag predictions | `python -m experiments.evaluate` |
| Export a checkpoint | `python -m experiments.export` |
| Compare direct and tag predictions | `python -m experiments.compare` |
| Evaluate a pair locally | `python -m experiments.judges.local_judge` |
| Compare two judges | `python -m experiments.judges.judge_agreement` |

[Training recipe](../docs/training.md) · [Evaluation protocol](../docs/benchmark.md)
