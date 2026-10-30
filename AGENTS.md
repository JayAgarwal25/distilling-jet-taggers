# Notes for coding agents

`jetkd` trains the jet taggers of the paper *How Far Can Foundation Models Be Distilled for Efficient
Jet Tagging?* ([arXiv](https://arxiv.org/abs/2610.29439)), from scratch or distilled from a teacher's
logits, and rebuilds the paper's tables and figures. Two things must keep working through any change:
the released checkpoints load, and the paper's tables come out the same.

## How the pieces fit

1. `scripts/get_data.py` writes the dataset, `data/toptagging_full.npz`.
2. A teacher's logits on every split go to `data/teachers/<teacher>_s<seed>_<split>.npz`, from
   `scripts/teacher_logits.py` (jetkd teachers), `scripts/import_logits.py` (any other pipeline) or the
   released archive.
3. `scripts/train.py` trains one run and writes `runs/<id>/`.
4. `scripts/summarize.py` turns the runs into `results/summary.json` and `results/analysis.json`;
   `scripts/benchmark.py` and `scripts/count_flops.py` write `results/benchmark.json` and `results/flops.json`.
5. `scripts/make_tables.py` and `scripts/make_figures.py` build the paper's tables and figures from these.
   `scripts/reproduce.py` runs evaluation, summary and tables in one call.

## Names

Run ids are `<model>__scratch__s<seed>` or `<model>__kd_<teacher>_t<teacher seed>__s<seed>`, for example
`part_200k__kd_lgatr_t1002__s1002`. The paper uses seeds 1001, 1002 and 1003. Students of `part`, `lgatr`
and `lgatr_slim` use the teacher run with their own seed; students of the other teachers use run 1001.

| Paper | Code |
|---|---|
| Transformer student | `transformer_200k`; width study `transformer_deep_{200k,20k,2k}`; depth study `transformer_200k_L<n>` |
| L-GATr-slim student | `lgatr_slim_200k`; `lgatr_slim_deep_{200k,20k,2k}`; `lgatr_slim_200k_L<n>` |
| ParT, MIParT, LorentzNet students | `part_200k`, `mipart_200k`, `lorentznet_200k` |
| teachers ParT, MIParT, L-GATr, L-GATr-slim | `part`, `mipart`, `lgatr`, `lgatr_slim` |
| ParT-f.t., OmniLearned-S | `part_pretrained`, `omnilearned_s` (fine-tuned in their own code bases) |
| L-GATr-slim ensemble | `lgatr_slim_ens` (mean logit of the three `lgatr_slim` runs) |
| Deep Sets + GNN | `deepsets_mp` (operation counts and timing only) |

Models are registered in `MODELS` and `REFERENCE_MODELS` in `src/jetkd/models/__init__.py`; the teachers
and students of each study are listed in `src/jetkd/study.py`.

## Where things are

| To change | Look at |
|---|---|
| a model, or add one | `src/jetkd/models/` (one file per family), registered in `models/__init__.py` |
| how a model trains | `src/jetkd/recipes.py` (`RECIPES`, `recipe_for`) and `src/jetkd/train.py` |
| the distillation loss | `src/jetkd/distillation.py` |
| the inputs | `src/jetkd/data.py` (dataset, `JetBatch`), `features.py`, `models/inputs.py` |
| the metrics | `src/jetkd/metrics.py` (rejection by linear interpolation of the ROC curve) |
| teacher logits | `src/jetkd/teachers.py`, `scripts/teacher_logits.py`, `scripts/import_logits.py` |
| the paper's runs | `src/jetkd/study.py`, written to `configs/runs.yaml` |
| tables and figures | `scripts/summarize.py`, `make_tables.py`, `make_figures.py` |
| progress output | `src/jetkd/log.py` (`log`, `duration`) |
| user documentation | `README.md` (install, released models, rebuilding the paper, training), `REPRODUCE.md` (retraining, timing) |

## Setup and checks

Install torch for the hardware first (on CPU: `pip install torch --index-url https://download.pytorch.org/whl/cpu`),
then `pip install -e ".[dev]"`. The tests use random jets, so they need neither the dataset nor a GPU.

Run after every change, on CPU, in seconds:

```bash
ruff check src tests scripts
pytest
python -m jetkd.study --check && python -m jetkd.reference --check
```

After a change to training, also run a short training on CPU:

```bash
python scripts/train.py --run transformer_200k_L1__scratch__s1001 --device cpu --workers 0 --limit 2048 --iterations 20
```

After a change to the numerics (next section), rebuild a table from the released checkpoints on a GPU with
`python scripts/reproduce.py <table> --paper <tables>` and check that it is unchanged. On CPU,
`--device cpu --batch-size 100 --limit 2000` only checks that the evaluation runs.

## What must not change

- Module and parameter names in `models/`: released checkpoints load with `strict=True`.
  `tests/test_models.py` pins every parameter count, so a changed count is a changed architecture.
- The numerics: `data.py`, `features.py`, `models/inputs.py`, `distillation.py` and `metrics.py` produce
  the paper's numbers.
- Evaluation runs inside `jetkd.teachers.deterministic()`. Without it, GPU evaluation of the
  Transformer, MIParT and LorentzNet differs between two calls and rej@0.3 moves in its last digits.
- Teacher logits are in the row order of `data/toptagging_full.npz`. Write them only with
  `scripts/teacher_logits.py` or `scripts/import_logits.py`, which check it.
- Generated files: `configs/runs.yaml` comes from `python -m jetkd.study`; `configs/models.yaml`,
  `recipes.yaml` and `RUNS.md` from `python -m jetkd.reference`. Never edit them by hand. `runs.yaml`
  lists the paper's runs only: train new experiments with `--model`, not by adding runs.
- `lgatr` and `lloca` are pinned exactly in `pyproject.toml`, as the checkpoints were trained on them.
- Logging only prints: it must not draw random numbers, move tensors or change the order of operations,
  so that a run stays identical to one without it (`tests/test_train.py` checks an exact resume).

## Common tasks

- New student: a module that maps a `JetBatch` to one logit per jet, an entry in `MODELS`, a recipe in
  `RECIPES` reachable from `recipe_for`, its parameter count in `tests/test_models.py`, then
  `python -m jetkd.reference`. `examples/distill_your_own.py` does the same at run time, without
  editing the package.
- New teacher: save its logits per split, `scripts/import_logits.py --format logits`, then
  `scripts/train.py --model <student> --teacher <name>`.
- Tag jets with a checkpoint: `examples/tag_jets.py`.

## Pitfalls

- On CPU without xformers, attention over packed jets builds a dense mask that grows with the square
  of the particles in the batch. Keep CPU batches near 100 jets.
- Logits on another GPU or on CPU differ by float32 round-off; for L-GATr-slim, ParT and MIParT a single
  logit can move by more than one unit. Compare metrics across devices, not logits.
- `scripts/train.py` writes `runs/<id>/best.pt`, so training a run id whose released checkpoint is in
  `runs/` replaces it. Train elsewhere with `--out`.
- `scripts/reproduce.py` reuses test predictions already under its `--out` (default `reproduced/`).
  Rebuilding tables from other checkpoints needs a new `--out`, or it silently reports the old ones.

## Conventions

- Minimal code, one-line docstrings, ruff with line length 100.
- Comment only where the code departs from its upstream source, and say how the departure was checked
  to give the same numbers.
- Never commit downloads or outputs: `data/`, `runs/`, `results/`, `reproduced/`, `tables/` and figures.
- When a command, flag, output file or table name changes, update `README.md` and `REPRODUCE.md`.
