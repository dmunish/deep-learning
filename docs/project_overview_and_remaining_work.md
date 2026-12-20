# PolarityBench: project overview, remaining work and GPU tasks

**Project name:** **PolarityBench**, a study of *therapeutic polarity blindness* in drug–disease link prediction.
(Working title of the paper: "Link predictors cannot tell a drug that treats a disease from one that harms in it: a mechanism, a shortcut trap, and a prospective test".)
The name is a working title I chose; rename freely.

Branch: `feat/phase-2-implementation`. Phase 1 (v1 audit) lives on `main`. Phase 2 code is in `src/v2`, tests in `tests/v2`.
Fuller detail: `docs/thesis_and_implementation.md`, `docs/phase2.md`, `docs/decisions.md`, `docs/gpu_runbook.md`.

## 1. The research in one page

**Problem.** Drug repurposing models trained on "indicated vs unlabeled" learn *plausibility*, not *polarity*. A drug that is
contraindicated for a disease often looks just as plausible as one that treats it, so it can score high.

**Contributions (in order).**
1. **Mechanism.** A synthetic world where polarity blindness is produced and measured.
2. **Shortcut trap.** Contraindication-aware training raises overall polarity AUROC, but the gain vanishes under oracle matching on the true confounder. Degree matching under-corrects. Metrics: matched polarity, within-drug polarity, disease-blind priors.
3. **Fix, or an honest negative.** A decoupled curriculum loss `L_BG + λ_IND·L_IND + λ_CONTRA·L_CONTRA`, judged by a pre-registered decision gate (`src/v2/decision_gate.py`).
4. **Prospective test.** Open Targets `drug_warning` 25.03 → 26.06: do models trained on the earlier snapshot rank newly flagged harmful pairs below plausibility-matched controls?

**Data.** OptimusKG v3.2, plus DrugCentral, SIDER, KEGG and Open Targets. Benchmark v2: seven-file contract, five splits, caliper-matched benefit/harm pairs, leakage suite (all checks pass).

## 2. Results already in hand (CPU, real data)

- Warm split: disease-blind indication-count prior scores 0.944 polarity; matched on that count it falls to 0.522.
- Cold drugs: indications-only GBDT 0.445 (below chance); with contraindication negatives 0.548 (degree-matched 0.464 → 0.546); Harm@10 0.099 → 0.075.
- Warm lift is visible in matched metrics but not in within-drug polarity (0.677 → 0.649), so it is not proof of interaction.
- Label-free KEGG signed-path baseline: 0.570 on cold drugs, 0.494 warm.
- Synthetic: joint-contra overall 0.710, degree-matched 0.600, oracle-matched 0.507.
- Prospective (151 newly flagged drugs, 6,908 pairs): every CPU model at chance (harm AUROC about 0.50, CIs include 0.5). Random controls would give a misleading 0.40, so controls are plausibility-matched.
- Label audit: 98.6% DrugCentral agreement is circular (all 19,657 contraindication edges come from DrugCentral).

## 3. Remaining work

### 3a. GPU tasks (you run these; order matters; commands in `docs/gpu_runbook.md`)
1. Epoch benchmark: `python -m src.v2.kge.cli epoch-bench --bench data/benchmark_v2 --device cuda --cu-per-hour <rate>`
2. Negative-sampling grid via `src.v2.kge.cli`: `grid --stage 1`, then `grid --stage 2 --seeds 42 43 44`, then `proposed`, `heads`, `aggregate`.
3. Decision gate: `python -m src.v2.decision_gate --test ... --cal ...` (verdict on the decoupled loss).
4. Two-tower: `python -m src.v2.twotower train --variant ind_only|joint_contra|decoupled ...`
5. Prospective scoring of deep models: `python -m src.v2.prospective_models --kind kge|twotower --cells ...`
6. TxGNN reference row: Phase 1 `src.models.txgnn.infer`, then `src.v2.eval.cli`.
7. Phase 1 Drive checkpoints: `python -m src.v2.diagnostics.phase1 sign-gap`.
8. Modal LLM probe: `src.v2.llm.modal_probe` with `preflight`, `run --dry-run`, `run`, `analyze`.
9. Pin library versions and verify Modal/GPU prices first.

After these, fill the `#todo` markers in `paper_v2/paper.typ` (Sec. 8 deep-model results, Sec. 9 deep-model prospective rows, Limitations) and run `make paper-v2`.

### 3b. Non-GPU work still open
- Clinician review of `results/label_audit/expert_review_sample.csv` (240 pairs, verdicts blank). Label validity is not established without it.
- SIDEKICK and WITHDRAWN tables were not obtained; those tiers are missing.
- Citations: several `refs.bib` entries say "Authors omitted" (only titles seen); Lozano arXiv id unconfirmed; POLAR seen only as a model card. EviAlign could not be found and was removed. Verify each before submission.
- PrimeKG contraindication-negatives baseline not reproduced (`contra_global_*` grid family is the closest).
- Anonymity checklist in `paper_v2/README.md` before submission.
- Cosmetic: `to_markdown` prints `n_diseases` as `150.000±0.000` in GBDT rows.

## 4. Reproducing the CPU results
`make v2-external`, `v2-audit`, `v2-cpu-baselines`, `v2-symbolic`, `v2-prospective`, `v2-mechanism`, `v2-figures`, `paper-v2`.
Tests: `python -m pytest tests -q` (399 pass).
