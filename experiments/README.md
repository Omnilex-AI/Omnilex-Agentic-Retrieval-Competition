# Experiments

Minimal experiment tracking for this repository.

## Files

- `registry.csv`: one row per experiment or submission
- `notes/`: human-readable experiment writeups and postmortems

## Registry Schema

Recommended header:

`timestamp,experiment_id,parent_id,scope,status,local_metric,public_score,artifact,artifact_id,notebook_version,runtime_status,decision,reason,notes`

## Conventions

- `experiment_id`: stable id, e.g. `rules_v1`, `explicit_v2`
- `scope`: `local`, `kaggle_kernel`, or `kaggle_submit`
- `status`: `planned`, `running`, `complete`, `failed`
- `local_metric`: local validation metric when available
- `public_score`: Kaggle public leaderboard score when available
- `artifact`: primary script or kernel path
- `artifact_id`: stable bundle or artifact identifier when one exists
- `notebook_version`: Kaggle notebook/kernel version or local release tag
- `runtime_status`: `ok`, `timeout`, `oom`, or other execution gate result
- `decision`: `submit` or `hold`
- `reason`: short gate rationale, e.g. `macro gain >= 0.005`
- `notes`: free-form context; commas must remain CSV-quoted

## Current Goal

Reduce the gap between local validation and public leaderboard performance.
