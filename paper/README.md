# Paper (Cure or Cause? A Reality Check on Polarity Blindness in Drug-Repurposing Models)

`paper.typ` is the paper; `numbers.json` holds every number, table and chart in it (built from `results/` by `python -m polarity.paper_numbers`);
`lib.typ` draws them. The old v2.0 draft is `archive_draft_v2.typ`.

Build: `make paper` (checks that `numbers.json` is current and that `paper.typ` has no typed number, then compiles `paper.pdf` with the `typst` Python package).

## References (task P4, done 2026-12-27)
Every entry in `refs.bib` was checked against the publisher's metadata (CrossRef), arXiv or the Hugging Face model page: authors, title, venue, year,
identifiers. Each sentence that cites a paper was checked against that paper's abstract; the full texts were not read. `tests/test_paper_numbers.py`
fails if the paper cites a key that is not in the file, if an entry is not cited, or if an author is "omitted".

Corrections made in the audit:
* "RGCNTD" was a mis-titled entry. The paper is PAMR (Zhou, Wang, Yu, arXiv 2407.07357), a signed chemical-gene model with a conflict-aware sampling strategy.
* The leakage benchmark (Briere et al., Bioinformatics 2026) found no evidence that node degree alone drives predictions, so it is no longer cited for degree shortcuts.
* The osteoarthritis paper does not compare negative-sampling choices, so it was removed; the sentence now cites the pharmacology-KG paper (hard negatives from failed assays and trials) and ARNS (curriculum negative sampling).
* The Kalogianni thesis could not be found (not in CrossRef, a web search or the Piraeus repository) and was removed. Restore it only if you have the document.
* Added: Guney et al. 2016 (network proximity, the idea behind the mechanism score), RotatE, ComplEx, Qwen3, Open Targets, DrugCentral, SIDEKICK, ChEMBL, and the Gemma 4 and MedGemma 2 model cards.
* The sentence on where the harmful labels come from now says what the data show (OptimusKG, SIDEKICK, ChEMBL), not "Open Targets".
* Removed unused entries (Lozano et al. on LLM safety, POLAR, "Authors omitted" placeholders).
* Not cited on purpose: the other papers in the Asta literature report (KGiA, UKEDR, HANAMI, Drug2Ways, KGML-xDTD, CAREPath, COMIC, DrugKLM, Messa and others). The report is a generic review and the paper does not lean on them.

## Anonymity checklist (double-blind)
Done and checked on the paper itself:
* No author names, no affiliations, no repository or personal URLs in `paper.typ`, `lib.typ`, `refs.bib` or the PDF text (only DOI links).
* PDF metadata: no author, creator is Typst, the title is set.
* The paper does not mention the Phase 1 repository, the workshop paper or "our earlier work".

Still to do before submission (not part of the paper file):
* Build the anonymised code archive that the paper promises (the reproducibility paragraph says it exists). `tools/modal_run.py`, `polarity/data/hub.py`,
  `docs/runbook.md` and `tests/test_hub.py` contain the GitHub account and repository name, and `plan/plan.yaml`, `archive/phase1` and `archive/phase2`
  contain names or account names: leave these out or rewrite them in the archive. `results/pilot/subgraph_check.json` has a local path.
* Do not upload the git history: commit author names and e-mail addresses are in it. Use `git archive` of a cleaned tree.
* The release 1.0 data are fetched from a public GitHub release (`hub.py`); an anonymous mirror of those files is needed for reviewers.

## Slides

`slides.typ` is the talk, written as a story: the problem, the data and the test, the models, the findings, the checklist. It runs to 25 slides plus 4 tables of detail at the end; there are no section dividers or recap slides. It is deliberately plain: default Typst fonts, one heading per slide, native lists and tables. A designed version (task P6) will follow, using this file as the storyboard.

- Build: `make slides` writes `slides.pdf`.
- Numbers: none is typed. Text uses `num("key")`, charts read `numbers.json`; `make paper-lint` checks the paper and the slides.
- Drawings and charts: `slides_lib.typ`. Add a number to a slide by adding its key in `polarity/paper_numbers.py`, not by typing it.
- Writing rules (also at the top of `slides.typ`): one idea per slide and the title is the claim; an example before the term; define a word once and keep using it; each slide uses only what earlier slides introduced; plain words and few numbers, each with what it means; show the failures and the limits; nothing below 18pt (`tests/test_slides.py` checks).
