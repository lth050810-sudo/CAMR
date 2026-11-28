# CAMR

This repository contains the CAMR implementation described in the paper.

The default CAMR configuration enables safe `IGNORE` decisions. An ignored
arrival never trains the current fact; when safe history is available, its
maintenance step contains history only. For an active equivalent record with
no retirement request, `IGNORE` requires current answer-token NLL <= 0.25
and a fresh greedy answer that matches the target exactly after normalization.

The default replay cap is `K=8`. With sufficient history, MERGE reserves
four uniform replay slots and selects up to four compatible targets. It uses
Plackett–Luce sampling without replacement, applying softmax to the learned
query–key logits of the eligible targets remaining at each draw. When a
strict subset is sampled, the actor objective includes the sum of the
conditional log probabilities of the draws. Unused target slots stay empty.

Replay and probe filtering compares historical records with the current
arrival. A conflicting record stays in memory and can be eligible for a later
arrival. Explicit replacements and authoritative updates to declared
single-valued slots retire old records. The writer's seven input features use
only the current arrival and observed history.

## Local assets

The repository contains no private paths. Set these variables before running:

```bash
export CAMR_DATA_ROOT=/path/to/WikiBigEdit/full_hf_viewer
export CAMR_MODEL_DIR=/path/to/Qwen3-8B-Base
export CAMR_ENCODER_DIR=/path/to/all-mpnet-base-v2
export CAMR_CHECKPOINT_ROOT=/path/to/camr_checkpoints
```

`CAMR_PYTHON` is optional; `supervise.py` otherwise uses the active Python
interpreter. `prepare.py` reads the committed source snapshot and never
rewrites training code.

- `prepare.py` prepares the experiment inputs.
- `train.py` launches the eight-GPU training workflow.
- `evaluate.py` performs the final evaluation.
- `supervise.py` supervises preparation, training, and evaluation.
- `source_snapshot/baselines/` contains the CAMR core implementation and its required protocol utilities.

Models, datasets, checkpoints, logs, and outputs are not included.

## Random Replay loss

The generic runner samples replay uniformly in `random_replay` mode. To give
the current fact half the loss and all replay facts together the other half,
pass the following options with a prepared manifest and a fresh output directory:

```bash
PYTHONPATH=source_snapshot torchrun --standalone --nproc-per-node=8 \
  -m baselines.run_engram_full --manifest "$MANIFEST" --output-dir "$OUTPUT" \
  --mode random_replay --seed 42 --replay-k 8 --steps-per-event 1 \
  --training-views 1 --training-loss role_mean --current-loss-weight 0.5
```

This explicit loss setting works with the default value of
`--matched-random-loss` (off). Omitting both loss options and that flag
selects the original token-mean objective.
