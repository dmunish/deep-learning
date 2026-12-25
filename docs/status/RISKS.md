# Risks and fallbacks

*Generated from `plan/plan.yaml`. Do not edit.*

| ID | Risk | Impact | Owner | Mitigation / fallback | Status |
|---|---|---|---|---|---|
| R1 | OptimusKG download fails or its files differ from the pilot subgraph | D1 blocked | T2 | compare hashes first; the pilot subgraph remains available locally as the fallback input | open |
| R2 | SIDEKICK file layout differs from the paper, so predicate names do not match | D2 yields an empty table | T2 | run `hub fetch sidekick --inspect`; the extractor fails loudly instead of writing nothing | open |
| R3 | Name-based drug mapping loses many external pairs | external tiers are thin | T2 | report coverage per source (D3); drop a source whose coverage is too low and say so | open |
| R4 | Some inputs are not redistributable (SIDER non-commercial, DrugCentral share-alike, KEGG academic) | public release restricted | any | keep the repo private until licences are checked; the hub never uploads raw sources, only derived files with --yes | open |
| R5 | Longer training changes the pilot conclusions | gate verdict may flip | T1 | the gate rule is pre-registered and unchanged; report both budgets | open |
| R6 | Modal credit runs out before the grid finishes | X1-X2 incomplete | T1 | run the cheapest stage-1 subset first (cells are resumable); fall back to the pilot preset | open |
| R7 | Gated model access (Llama, TxGemma) not granted in time | fewer LLM models | T3 | Qwen3 models need no gating; substitute Qwen3-32B for TxGemma | open |
| R8 | Labels are database-derived with no clinical validation | validity of every harm claim | any | independent comparison in D6; state the limitation; a clinician sample exists in archive/phase1/docs | open |
