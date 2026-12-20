# Project Management & Documentation Hub (`docs/pm/`)

This folder centralizes task tracking, cross-team dependencies, system architecture, metric reporting, coding rules for humans/AI agents, and Git workflow for **Cure or Cause?**.

## Document Directory

| File | Purpose | Who Updates It |
|---|---|---|
| [task_and_milestone_tracker.md](task_and_milestone_tracker.md) | Live status of Stages 1–5 (`M0`–`M18`), teammate prerequisites, % completion, and **"Can I start now?"** readiness | All members (at each module hand-off) |
| [collaboration_and_git_workflow.md](collaboration_and_git_workflow.md) | Branch naming, PR pairing reviews, `.gitignore` policy, folder structure rules, and hand-off protocol | Repo owner (B) & all contributors |
| [architecture_and_modules.md](architecture_and_modules.md) | End-to-end pipeline architecture, module I/O contracts, shared helpers, and known codebase improvements needed | B, C, D (when interfaces change) |
| [metrics_and_reporting_tracker.md](metrics_and_reporting_tracker.md) | Strictly verified metrics ledger (populated **only** from `results/` outputs—zero hardcoded/assumed numbers) | B (master tables), C & D (model logs), A (validation) |
| [agent_coding_and_reporting_rules.md](agent_coding_and_reporting_rules.md) | Mandatory rules for AI agents & developers: modularity, no hardcoded/assumed metrics, comments, leakage prevention, testing | Maintainers (enforced in PR reviews) |
| [progress_and_risk_log.md](progress_and_risk_log.md) | Stage-gate sign-offs, active blockers, fallback triggers, and technical debt / improvement backlog | All members during stage syncs |

*Synced 2026-12-20 with Phase 2 (`phase_2_execution_plan.md`, branch `phase-2`): the task tracker and risk log now track `M0.x`-`M4.x`; Phase 1 `M0`-`M18` is archived. The metrics ledger has a Phase 2 section 0 and keeps the frozen Phase 1 v1 sections below it.*

## Ground Rules
1. **Source of truth for project scope:** [phase_2_execution_plan.md](../../phase_2_execution_plan.md) (Phase 1 scope: [project.md](../../project.md))
2. **Source of truth for schema deviations:** [schema_notes.md](../schema_notes.md) and [decisions.md](../decisions.md)
3. **Never write unverified or placeholder numbers as real results** in any tracker, README, or paper draft. Every real metric must trace back to a script output in `results/`.
