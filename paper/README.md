# Paper draft (therapeutic polarity blindness)

`paper.typ` is a draft with real numbers only where they exist (synthetic mechanism sweep, CPU baselines on the real benchmark).
Every `#todo[...]` marks a result that needs the GPU runs in `docs/gpu_runbook.md`. Nothing in a `#todo` is a claim.

Build: `make paper-v2` (uses the `typst` Python package; compiled successfully with typst 0.15).

## References: what was and was not verified
Located and metadata confirmed by search (abstract level, not full text): TxGNN, OptimusKG, the leakage benchmark (Bioinformatics), K-Paths,
DrugReason, ARNS (AAAI-26), Bernett et al. (arXiv 2609.10193), the Lozano et al. title and authors. Several entries still say "Authors omitted"
because only a title was seen: fill them in from the source before submitting. The Lozano arXiv number came from third-party notes and was not
confirmed. POLAR was seen only as a Hugging Face model card. **EviAlign** (cited in an earlier literature note) could not be found by search and
was removed from the paper. Read each cited paper before relying on anything beyond its abstract.

## Anonymity checklist (double-blind)
* No author names (the draft has none), no repo links; use an anonymised mirror for code.
* Your Phase 1 repo is indexed publicly and contains commit history and author metadata: do not link it, and do not cite Phase 1 results as "our earlier repo".
  Cite Phase 1 as "anonymous (2026)" or fold its findings into this paper.
* Strip `git` author fields from any archive you upload; check `results/**/*.json` and figure metadata for local paths and usernames.
