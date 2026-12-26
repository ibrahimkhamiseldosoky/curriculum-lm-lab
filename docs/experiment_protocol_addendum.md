# Experiment protocol addendum (pre-main engineering record)

- Date: 2026-12-27 (UTC/local)
- Status: written and committed **before** any main-matrix run starts.
- Relation to protocol v1.0 (`docs/experiment_protocol.md`): v1.0 is unchanged.
  Nothing below alters hypotheses H1-H4, arm definitions, seeds, token budget,
  evaluation cadence, primary/secondary metrics, statistical rules or the
  practical-significance threshold.

## A1. Checkpoint/JSONL durability hardening

Commit `a091e0a` (after the protocol freeze, before main runs):

- `save_checkpoint` writes to a temporary file, flushes and `os.fsync`s it,
  then atomically replaces the destination.
- `Trainer` fsyncs JSONL logs before every checkpoint and writes
  `summary.json` through a flushed/fsynced temporary file.
- `run_matrix._latest_checkpoint` loads and verifies candidate checkpoints
  (newest first) and falls back to the newest valid periodic checkpoint if a
  host crash left the newest file truncated/zero-filled.

Reason: a host restart during the pilot matrix left the incomplete run
`pilot_m4_B_seed101_1p5M` with zero-filled JSONL tails and two unreadable
checkpoint files. That incomplete directory is preserved under
`results/incident_20261227_host_restart/` and is not counted as a pilot run;
pilot B was executed fresh. The completed pilot A run (written before this
hardening) still loads and validates.

Scope: engineering durability only. No change to model, optimizer, LR
schedule, sampler distributions, probe sets, difficulty buckets, data, seeds,
evaluation, budget or outputs.

## A2. Exact metric replay across resume

Commit `0e261a2` (before main runs):

- The trainer now saves its logging-interval accumulators (`int_steps`,
  `int_loss_sum`, `int_time`, `int_tokens`) in the checkpoint
  `trainer_state` and restores them on resume; a run that starts at step 0
  initializes them once.

Reason: the first deliberate resume proof (`results/resume_check_attempt1/`)
matched the uninterrupted adaptive pilot in model, optimizer, scaler, sampler,
tracker, RNG, step/token counters, sampled IDs, validation evals and summary,
but differed in one windowed log metric (`metrics.jsonl` step 50
`train_loss`) because the interval accumulator restarted at the resume
boundary. After the fix, a fresh from-scratch interruption/resume proof
(`results/resume_check/`) matches the uninterrupted pilot in every check of
`scripts/compare_runs.py --require-config-equal`, including per-step metrics.

Scope: checkpoint completeness and exact metric replay only. No change to
training updates, sampling or evaluation.

## A3. Main-matrix code provenance

- The main matrix is launched from the clean worktree at the commit that
  includes this addendum (and A1/A2); all 12 main runs must record the same
  git commit and `dirty: false` in `run_metadata.json`.
- Pilot provenance intentionally differs: pilot A was run at `737b236`,
  pilots B/C/D at `a091e0a`; the pilot is descriptive only and no confirmatory
  claim uses pilot losses. The resume proof re-run used `0e261a2`.
- No code changes are planned during main. If an engineering fault requires a
  change, it must be recorded in a new dated addendum before any affected main
  run is (re)executed; completed run directories are never modified, and
  failed/invalid runs are never counted.
