# Working in this repository

1. **Configuration lives in `config/`.** No hard-coded paths, thresholds, URLs, prices or budgets in code. Add a key
   to the YAML and read it through `polarity.core.config` / `polarity.core.paths`.
2. **Data comes from the hub** (`python -m polarity.data.hub`). Do not copy parquet files around by hand; verify
   with `hub verify`. Releases are immutable: change the config and bump `benchmark_version` instead.
3. **No typed numbers.** A number in a table, the paper or a message to a teammate comes from a result file. Add it
   to `plan/ledger.yaml`; `make status` renders it, and shows `PENDING` until the file exists.
4. **Plan = `plan/plan.yaml`.** Mark a task `done` only with `evidence:` files that exist (the renderer and CI
   reject it otherwise). Then `make status` and commit `docs/status/` with the change.
5. **Every run states its inputs.** Result files record the benchmark release they used; never mix results from
   different releases in one table.
6. **Tests.** `make check` must pass before opening a PR. Models and metrics get a small deterministic test; GPU-only
   code paths are marked `# pragma: no cover` and exercised through a CPU smoke configuration.
7. **Decisions** that change a definition, a threshold or the scope are appended to `docs/decisions.md` with their
   reason. Pre-registered rules (the decision gate) are not changed after results are seen.
8. **Branches.** `main` is protected by review. Work on a short-lived branch, keep commits focused, and do not commit
   data, checkpoints or large prediction files (`.gitignore` already excludes them).
9. **Report faithfully.** A failed gate, a negative result or a skipped step is stated as such, in the paper's
   limitations as well as in the log.
