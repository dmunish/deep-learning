// DRAFT. Uncompiled. Every #todo marks a result that does not exist yet (needs GPU runs, see docs/gpu_runbook.md).
// Numbers outside #todo come from: results/mechanism/synthetic_sweep_v2.json and results/v2_cpu_baselines/summary.json.
// Build: typst compile --root . paper_v2/paper.typ paper_v2/paper.pdf   (double-blind: no authors, no repo links)

#set page(paper: "a4", margin: (x: 2.2cm, y: 2.4cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10pt)
#set par(justify: true, leading: 0.62em, spacing: 0.9em)
#set heading(numbering: "1.1")
#let todo(body) = text(fill: rgb("#b00020"))[\[TODO: #body\]]

#align(center)[
  #text(size: 15pt, weight: "bold")[Therapeutic Polarity Blindness: When Drug Repurposing Models Rank Harm Beside Benefit, and Why Contraindication Negatives Only Partly Fix It]
  #v(0.3em) Anonymous submission
]

= Abstract
Link-prediction models for drug repurposing are trained and scored on whether a drug is _indicated_ for a disease, so a drug that _harms_ the disease (a contraindication, a withdrawal, a boxed warning) is, from the objective's point of view, just another plausible pair. We call the resulting failure _therapeutic polarity blindness_ and study it with three tools: (i) a controlled synthetic world in which the correlation between drug connectivity and harm is a knob; (ii) a leakage-checked benchmark with tiered harm labels and shortcut-robust metrics; and (iii) a temporal test on labels that appeared after the training snapshot. Our central finding so far is a caution: adding contraindications to training raises headline polarity AUROC, but in the synthetic world _all_ of that gain disappears once pairs are matched on the true drug-level confounder, and matching on an observable proxy (degree) under-corrects. On the real benchmark a disease-blind prior that only counts a drug's training indications reaches 0.94 polarity AUROC on the warm split. #todo[headline result of the deep models and of the curriculum loss; state it as a negative result if the pre-registered gate fails.]

= Introduction
Repurposing candidates are ranked by how likely a drug is to treat a disease. Standard metrics (Hits\@k, AUROC against unlabeled pairs) reward recovering known indications and are silent on what else sits in the top ranks. We ask a narrower question than "is the model accurate": _does the model separate drugs that help a disease from drugs that are known to harm it?_ A model that cannot do so is unsafe to use for candidate prioritisation even if its Hits\@10 is high.

Three observations motivate the study. First, on the real benchmark the degree of a drug alone separates harm from benefit with AUROC 0.34 (a rank-reversed signal: harmful drugs are better connected), so any model that absorbs connectivity looks _worse than chance_ at polarity. Second, the obvious remedy, training with contraindications as negatives, appears to work. Third, the synthetic experiment in Section 4 shows that this apparent success can be pure shortcut learning. Our contributions: #todo[finalise after results: (1) the mechanism and its shortcut decomposition; (2) benchmark and metric suite; (3) the curriculum loss, or its negative result; (4) prospective test.]

= Related work
_Contraindications as a prediction target._ TxGNN @txgnn scores both indications and contraindications with a graph foundation model and reports zero-shot gains for each; we use it as a reference rather than a leakage-free comparator because its PrimeKG training graph contains most benchmark indications. _Contraindications and clinical failures as negatives._ A PrimeKG R-GCN thesis mixes contraindication negatives with random ones @kalogianni; a pharmacology-KG study mines clinical-stage-graded failures from ChEMBL as hard negatives @pharmacologykg; negative-sampling comparisons exist for biomedical KGs @oa_kge. Our grid is a controlled study of _where_ such negatives enter the loss, and our metrics ask whether the gain survives shortcut control. _Leakage and degree._ @leakage show that, for indication-vs-random triples, decoder-only models do not predict indications from degree alone (degree-preserving permutation collapses MRR). We study a different contrast, indication-vs-contraindication, where connectivity and harm are correlated; the two findings are compatible. _Signed or direction-aware graphs._ EviAlign @evialign addresses therapeutic direction at graph-construction time by re-labeling edges from literature; we address it at the training-objective level and show how to audit it. _LLMs with graph context._ K-Paths @kpaths and DrugReason @drugreason ground LLMs in KG paths; our probe ablates signed, shuffled and random context. _Name collision._ "Polarity blindness" also names failures of LLM safety guardrails under negation @lozano; our usage concerns biological relation sign in drug--disease ranking. #todo[verify every entry marked UNVERIFIED in refs.bib before submission.]

= Problem and metrics
A benchmark pair is (drug, disease) with a tier: _indication_, one of four headline harm tiers (_contraindication\_abs_, _contraindication\_rel_, _warning\_boxed_, _withdrawn_), _adr\_signal_, or _unknown_. Pairs labeled both indication and a harm tier are _dual\_polarity\_overlap_ and excluded from training signal and tests. We report:
- _Utility_: Hits\@10 (filtered), indication-vs-unlabeled AUROC.
- _Harm_: Harm\@10 and an ordinal-weighted variant (weights 3/2/1 by tier).
- _Polarity AUROC_: per disease, benefit drugs vs harm drugs, macro-averaged.
- _Shortcut-robust polarity_: the same AUROC inside bins of a drug covariate (degree, number of training contraindications, number of training indications), and _within-drug polarity_: for a drug that is indicated for one disease and harmful for another, is its within-disease percentile rank higher for the indication? A score that depends only on the drug cannot exceed 0.5 on this metric.
- Cold-drug polarity: the same metrics on splits whose test drugs have no training labels.
Every disease-blind prior (degree, contraindication count, indication count) is passed through the identical code and defines the floor a model must beat.

= Mechanism: a synthetic world
Each drug has an activity $a_d$; a pair is related with probability increasing in $z_d dot w_j + a_d$; a related pair is harmful with probability $sigma(rho a_d + beta u_d dot v_j)$. The scalar $rho$ is the connectivity--harm confound and $beta$ a learnable polarity signal. We train an embedding scorer under three objectives (indications vs unlabeled; contraindications also as negatives; decoupled IND and CONTRA heads) and evaluate on held-out pairs (8 seeds per cell).

#figure(table(columns: 6, align: center,
  [$rho$], [arm], [overall], [degree-matched], [activity-matched (oracle)], [shortcut gap],
  [0.0], [joint contra], [0.499], [0.494], [0.498], [0.005],
  [1.0], [joint contra], [0.585], [0.530], [0.488], [0.055],
  [2.0], [joint contra], [0.710], [0.600], [0.507], [0.110],
  [2.0], [decoupled], [0.711], [0.586], [0.500], [0.125],
  [2.0], [indications only], [0.571], [0.595], [0.500], [-0.024],
  [2.0], [degree prior], [0.262], [0.490], [0.496], [-0.228]),
  caption: [Polarity AUROC in the synthetic world (mean of 8 seeds; SDs in `results/mechanism/synthetic_sweep_v2.md`). The oracle column matches on the true activity and is ≈0.5 for every arm and every $rho$.])

Findings. (1) Indication-only training sits at or below chance (0.45 at $rho$=0.5--1). (2) Contraindication-aware training raises the overall metric with $rho$, but under oracle matching every arm is at 0.50: the gain is a drug-level propensity, not an interaction. (3) Degree matching leaves 0.53--0.60, i.e. an observable proxy under-corrects, so degree-matched metrics alone can reward shortcut learners. (4) At $rho$=0 with more capacity (dim 16, weaker weight decay) joint negatives reach 0.534, a small genuine interaction effect; an MLP scorer does not help and the decoupled head stays at 0.51. (5) The decoupled objective is indistinguishable from joint negatives here. This world is built to have the property it exhibits; it shows the mechanism is _sufficient_, not that it is what happens in OptimusKG.

= Benchmark
Built from OptimusKG v3.2 with a frozen seven-file contract, five splits (warm, three cold-drug splits by Tanimoto component, a UMAP-style embedding split, target/ATC group, and a double-cold split), degree-caliper matched benefit/harm pairs, and an automated leakage suite (background triples carry no drug--disease label relation; no inverse leakage; cold drugs disjoint; Tanimoto cross-partition below threshold; no train--test component overlap). Real build: 45,406 indication, 11,379 contraindication\_abs, 174,422 warning\_boxed, 50,860 withdrawn and 12,429 dual-polarity pairs; all leakage checks pass. Limitations that change interpretation: the UMAP split uses an SVD stand-in, the target/ATC split groups by primary target because no ATC table was supplied, no external safety table fills _contraindication\_rel_, 7,866 drugs have no structure (forced to train in structure-based splits), and about 30% of OptimusKG edges lack literature support @optimuskg. Clinical validation of labels has not been done.

= Disease-blind priors and a tabular check on the real benchmark
#figure(table(columns: 6, align: center,
  [split], [model], [polarity], [matched: degree], [matched: \#indications], [within-drug],
  [warm], [degree prior], [0.340], [0.499], [0.106], [0.500],
  [warm], [indication-count prior], [0.939], [0.974], [0.513], [0.500],
  [warm], [GBDT, indications only], [0.554], [0.669], [0.440], [0.742],
  [warm], [GBDT, + contraindication negatives], [0.645], [0.727], [0.567], [0.792],
  [cold (Tanimoto)], [degree prior], [0.349], [0.477], [n/a], [0.500],
  [cold (Tanimoto)], [GBDT, indications only], [0.639], [0.630], [n/a], [0.807],
  [cold (Tanimoto)], [GBDT, + contraindication negatives], [0.661], [0.640], [n/a], [0.822]),
  caption: [Test partition, macro over diseases. GBDT rows are a single seed on a 150-disease, 1,500-drug subsample (non-DL sanity check). Label-count covariates are constant for cold drugs, so those matched metrics are undefined.])

Two points. First, on the warm split a prior that never looks at the disease and only counts a drug's training indications reaches 0.94, and matching on degree does not remove it (0.97); matching on the indication count does (0.51). Warm polarity must therefore be read with indication-count matching or not at all. Second, with that control a blind tabular model is below chance (0.44) and contraindication negatives lift it to 0.57, with higher within-drug polarity (0.74 to 0.79). On the cold split the gain is small (0.639 to 0.661) and Harm\@10 gets worse (0.117 to 0.150). These are one-seed, subsampled sanity checks, not headline results.

= Methods under test
_Backbones_: RotatE and ComplEx (pure PyTorch). _Negative-sampling grid_: uniform; contraindication-mixed with fraction $alpha$, static or dynamic, applied globally or only inside the indication stream; degree-based and PU-style negatives. _Decoupled curriculum loss_: $L = L_"BG" + lambda_"IND" L_"IND" + lambda_"CONTRA" L_"CONTRA"$ with a curriculum on $alpha(t)$ inside $L_"IND"$ only. _Inductive two-tower_: fingerprint plus signed target-action tower for drugs, gene tower for diseases, separate IND and CONTRA heads. The promotion rule between grid stages and the gate that decides whether the curriculum loss is a method contribution are fixed before results exist (`decision_gate.py`): it must beat joint negatives by 0.01 on within-drug polarity, not lower degree-matched polarity, keep Hits\@10 within 0.02, and win in two of three seeds.

= Results on the deep models
#todo[Table: grid cells x {Hits\@10, polarity, matched polarity, within-drug, Harm\@10}, 3 seeds, cold-drug split. Fill from results/neg_sampling_grid after the GPU runs, and the decision-gate verdict.]
#todo[Two-tower variants on cold splits; heads ablation; diagnostics (norm vs degree, score vs contraindication count, polarity drift).]
#todo[TxGNN reference row via src.v2.eval.cli, with the PrimeKG leakage caveat.]

= LLM probe
#todo[Qwen3-8B, Llama-3.1-8B, TxGemma-27B x {zero-shot, undirected, signed, shuffled, random, name-masked}, template sensitivity. Phase 1 evidence: on 164 diseases signed beat shuffled by +0.097 (CI 0.036 to 0.162) and random text by +0.127, but not zero-shot (+0.053, CI -0.001 to 0.111) or undirected (+0.039); report as such.]

= Prospective validation
#todo[Open Targets snapshot delta: did a model trained on the old snapshot rank newly withdrawn / boxed-warning pairs below degree-matched controls? Report harm AUROC, matched harm AUROC, paired accuracy and percentile, with the degree and contraindication-count priors as the floor to beat.]

= Limitations
Synthetic evidence shows sufficiency, not occurrence. Labels are database-derived, not clinically adjudicated, and 30% of source edges lack literature support. Harm tiers are heterogeneous: boxed warnings and withdrawals are drug-level facts propagated to diseases by shared pharmacological targets (a design choice), whereas contraindications are disease-specific; per-tier results are required. The cold-drug splits depend on stand-in groupings noted above. Drug-level shortcuts are only partly removable by observable covariates; within-drug polarity is the strongest control but needs drugs that appear in both roles. #todo[budget-limited grid, number of seeds, anything that fails.]

#bibliography("refs.bib", style: "ieee")
