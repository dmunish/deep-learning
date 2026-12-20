# Paper draft (therapeutic polarity blindness)

`paper.typ` is a draft with real numbers only where they exist (synthetic mechanism sweep, CPU baselines on the real benchmark).
Every `#todo[...]` marks a result that needs the GPU runs in `docs/gpu_runbook.md`. Nothing in a `#todo` is a claim.

Build: `typst compile --root . paper_v2/paper.typ paper_v2/paper.pdf` (Typst not installed on the machine that wrote this; the draft is uncompiled).

## References that need verification before submission
`refs.bib` entries marked `UNVERIFIED` came from literature notes, not from reading the papers (Lozano et al.; EviAlign; POLAR; ARNS; arXiv 2609.10193).
Open each, confirm title/venue/claims, and fix the entry or delete the sentence that cites it.

## Anonymity checklist (double-blind)
* No author names (the draft has none), no repo links; use an anonymised mirror for code.
* Your Phase 1 repo is indexed publicly and contains commit history and author metadata: do not link it, and do not cite Phase 1 results as "our earlier repo".
  Cite Phase 1 as "anonymous (2026)" or fold its findings into this paper.
* Strip `git` author fields from any archive you upload; check `results/**/*.json` and figure metadata for local paths and usernames.
