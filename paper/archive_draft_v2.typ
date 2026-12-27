// ARCHIVED: the v2.0 draft (pilot benchmark, typed numbers). Not compiled; kept for its related-work and mechanism text, which P2 reuses.
// Relative paths (figures/, refs.bib) resolve only if this file is moved back to paper/.
// DRAFT. Every #todo marks a result that does not exist yet (GPU runs; see docs/gpu_runbook.md). Text outside #todo uses only
// results that exist in results/: mechanism/, v2_cpu_baselines/, symbolic_cpu/, prospective_cpu/, label_audit/.
// Build: make paper-v2   (typst via the python package; root = repository root). Double-blind: no authors, no repo links.

#set page(paper: "a4", margin: (x: 2.2cm, y: 2.4cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10pt)
#set par(justify: true, leading: 0.62em, spacing: 0.9em)
#set heading(numbering: "1.1")
#set figure(placement: auto)
#let todo(body) = text(fill: rgb("#b00020"))[\[TODO: #body\]]

#align(center)[
  #text(size: 15pt, weight: "bold")[Therapeutic Polarity Blindness: Drug-Repurposing Models Rank Harm Beside Benefit, and Contraindication Negatives Only Partly Fix It]
  #v(0.3em) Anonymous submission
]

#heading(numbering: none)[Abstract]
Link-prediction models for drug repurposing are trained and scored on whether a drug is _indicated_ for a disease, so a drug that _harms_ the disease (a contraindication, a withdrawal, a boxed warning) is, to the objective, just another plausible pair. We call the resulting failure _therapeutic polarity blindness_ and study it with a controlled synthetic world, a leakage-checked benchmark with tiered harm labels, shortcut-robust metrics, and a temporal test on warning labels that appeared after the training snapshot. Three findings so far. (i) In simulation, contraindication-aware training raises headline polarity AUROC, but the gain vanishes when pairs are matched on the true drug-level confounder, and matching on an observable proxy (degree) under-corrects. (ii) On the real benchmark, a disease-blind prior that only counts a drug's training indications scores 0.944 polarity AUROC on the warm split and 0.522 once matched on that count; on cold drugs a tabular model trained on indications alone is below chance (0.445) and contraindication negatives lift it to 0.548 with Harm\@10 falling from 0.099 to 0.075. (iii) No model we can run on CPU, including the tabular models and a signed KEGG path baseline, flags drugs that later received withdrawals or boxed warnings (harm AUROC 0.50, CI 0.49--0.52). #todo[headline result of the deep models and of the decoupled curriculum loss; if the pre-registered gate fails, state it as a negative result and keep (i)--(iii) as the contribution.]

= Introduction
Repurposing candidates are ranked by how likely a drug is to treat a disease. Standard metrics (Hits\@k, AUROC against unlabeled pairs) reward recovering known indications and are silent on what else sits in the top ranks. We ask a narrower question: _does the model separate drugs that help a disease from drugs known to harm it?_ A model that cannot is unsafe for candidate prioritisation however high its Hits\@10.

Three observations motivate the study. First, on the real benchmark a drug's degree alone separates harm from benefit with AUROC 0.333 on the warm split (harmful drugs are better connected), so a model that absorbs connectivity looks _worse than chance_ at polarity. Second, the obvious remedy, training with contraindications as negatives, appears to work. Third, our simulation shows this apparent success can be pure drug-level shortcut learning, and our real-data controls show how much survives. Contributions: (1) the mechanism and its decomposition into overall, proxy-matched and oracle-matched polarity (Sec. 4); (2) a benchmark and a metric suite whose controls (matched polarity, within-drug polarity, disease-blind priors) can tell shortcut from interaction (Secs. 3, 5); (3) a pre-registered test of whether a decoupled curriculum loss beats plain contraindication negatives (Sec. 7) #todo[result]; (4) a temporal test with plausibility-matched controls (Sec. 9).

= Related work
_Contraindications as a prediction target._ TxGNN @txgnn scores indications and contraindications with a graph foundation model; we use it only as a reference row because its PrimeKG training graph already contains most benchmark indications. _Contraindications and clinical failures as negatives._ A PrimeKG R-GCN thesis mixes contraindication negatives with random ones @kalogianni; a pharmacology-KG study mines clinical-stage-graded failures from ChEMBL as hard negatives @pharmacologykg; negative-sampling comparisons exist for biomedical KGs @oa_kge. Our grid isolates _where_ such negatives enter the loss and judges them by shortcut-controlled polarity. _Leakage and degree._ @leakage show that for indication-vs-random triples, decoder-only models do not predict indications from degree alone (degree-preserving permutation collapses MRR). We study a different contrast, indication-vs-contraindication, where connectivity and harm are correlated; the findings are compatible. _Signed or direction-aware graphs._ RGCNTD @rgcntd predicts polar (activating or inhibiting) versus non-polar chemical--gene interactions and sign-aware contrastive learning has been applied to repositioning @signaware; these inject sign through the encoder or graph, whereas we ask whether the _training objective_ separates harm from benefit and how to audit it. _Curriculum negatives._ ARNS @arns combines structural, relation-aware and uniform negatives under a difficulty curriculum for inductive KG completion; our curriculum differs in its target (contraindications as _verified_ hard negatives, scheduled inside the indication stream only) and in that its benefit is judged by shortcut-controlled polarity, not MRR. _Shortcut auditing._ Bernett et al. @bernett show for protein--protein interaction data that random splits create topological shortcuts and that high-confidence negatives amplify the functional-relatedness shortcut; we make the analogous point for drug--disease polarity and add an oracle-matched control in simulation. _LLMs with graph context._ K-Paths @kpaths and DrugReason @drugreason ground LLMs in KG paths; our probe ablates signed, shuffled and random context. _Name collisions._ "Polarity blindness" also names LLM safety failures under negation and antonym substitution @lozano and negation errors in radiology report evaluation (POLAR @polar); ours is the biological sign of a drug--disease relation in a ranking.

= Problem and metrics
A pair (drug, disease) carries a tier: _indication_; a headline harm tier (_contraindication\_abs_, _contraindication\_rel_, _warning\_boxed_, _withdrawn_); the weaker _adr\_signal_; _dual\_polarity\_overlap_ (benefit and harm labels, excluded from training signal and evaluation); or _unknown_. Unknown is never treated as safe. We report Hits\@10 (other known benefit drugs filtered), Harm\@10 and an ordinal-weighted variant (3/2/1 by tier), and polarity AUROC (per disease, benefit vs harm drugs, macro-averaged), plus controls against drug-level shortcuts:
- _Matched polarity_: the same AUROC inside quantile bins (8) of a drug covariate: degree, number of training contraindications, number of training indications. Undefined (reported `n/a`, never 0.5) when the covariate is constant, as for label counts on cold-drug splits.
- _Within-drug polarity_: for a drug indicated for one disease and harmful for another, is its within-disease percentile higher where it is indicated? A drug-level score gives exactly 0.5 _when every disease ranks the same candidate pool_; with coverage-limited scorers the percentile depends on which drugs were scored (the degree prior reaches 0.601 on the KEGG common support), so within-drug values are compared only between scorers with identical support.
- _Disease-blind priors_ (degree, contraindication count, indication count) pass through identical code and set the floor a model must beat.

= Mechanism: a synthetic world
Each drug has an activity $a_d$; a pair is related with probability increasing in $z_d dot w_j + a_d$; a related pair is harmful with probability $sigma(rho a_d + beta u_d dot v_j)$. The scalar $rho$ is the connectivity--harm confound, $beta$ a learnable polarity signal. We train one embedding scorer under three objectives (indications vs unlabeled; contraindications also as negatives; decoupled IND and CONTRA heads) and evaluate on held-out pairs (8 seeds per cell).

#figure(image("figures/fig0_mechanism.png", width: 100%),
  caption: [Polarity AUROC versus confound strength $rho$ in the synthetic world: overall, matched on observed degree, and matched on the true activity (oracle). Every arm is at 0.5 under oracle matching.])

#figure(table(columns: 6, align: center,
  [$rho$], [arm], [overall], [degree-matched], [oracle-matched], [shortcut gap],
  [0.0], [joint contra], [0.499], [0.494], [0.498], [0.005],
  [1.0], [joint contra], [0.585], [0.530], [0.488], [0.055],
  [2.0], [joint contra], [0.710], [0.600], [0.507], [0.110],
  [2.0], [decoupled], [0.711], [0.586], [0.500], [0.125],
  [2.0], [indications only], [0.571], [0.595], [0.500], [-0.024],
  [2.0], [degree prior], [0.262], [0.490], [0.496], [-0.228]),
  caption: [Synthetic world, mean of 8 seeds (SDs in the results file). Shortcut gap = overall minus degree-matched.])

(1) Indication-only training sits at or below chance (0.45 at $rho$=0.5--1). (2) Contraindication-aware training raises the overall metric with $rho$, but under oracle matching every arm is at 0.50: the gain is a drug-level propensity, not an interaction. (3) Degree matching leaves 0.53--0.60, so an observable proxy under-corrects. (4) At $rho$=0 with more capacity (dim 16, weaker weight decay) joint negatives reach 0.534, a small genuine interaction effect; an MLP scorer does not help and the decoupled head stays at 0.51. (5) The decoupled objective is indistinguishable from joint negatives. The world is built to have the property it exhibits: it shows the mechanism is _sufficient_, not that it occurs in OptimusKG, and its exact numbers depend on tuned regularisation.

= Benchmark
Built from OptimusKG v3.2 with a frozen seven-file contract, five splits, degree-caliper matched benefit/harm pairs and an automated leakage suite (background triples carry no drug--disease label relation; no inverse leak; cold drugs disjoint across partitions; Tanimoto cross-partition similarity below threshold; double-cold entities unseen; matched pairs consistent). Splits: warm; three cold-drug splits (Morgan-fingerprint Tanimoto components at 0.6, a UMAP partition into 40 clusters, and ATC-based groups); and double-cold. Label counts: 45,338 indication, 11,379 contraindication\_abs, 13,896 contraindication\_rel, 173,250 warning\_boxed, 50,860 withdrawn, 35,419 adr\_signal and 12,497 dual-polarity pairs; all leakage checks pass.

_Label provenance matters._ All 19,657 OptimusKG contraindication edges come from DrugCentral, and 55,378 of 61,399 indication edges come from Open Targets. Agreement with DrugCentral (98.6% on covered drugs) is therefore mapping consistency, not validation, and the DrugCentral-derived _contraindication\_rel_ rows are same-source additions. The drug-level flags agree with Open Targets warnings (withdrawn: precision 0.995, recall 0.692; boxed: 0.978, 0.929) but both trace to ChEMBL. About 30% of OptimusKG edges lack literature support @optimuskg. A 240-pair stratified sample is prepared for expert review; clinical validation has not been done. Drug-level flags become pair labels only for diseases whose benefit drugs share a pharmacological target with the flagged drug, so they mark plausible-but-unsafe candidates, not documented disease-specific contraindications.

= Disease-blind priors, a tabular check and a pathway baseline on the real benchmark
#figure(table(columns: 7, align: center,
  [split], [model], [polarity], [matched: degree], [matched: \#indic.], [within-drug], [Harm\@10],
  [warm], [degree prior], [0.333], [0.475], [0.169], [0.500], [0.030],
  [warm], [indication-count prior], [0.944], [0.967], [0.522], [0.500], [0.001],
  [warm], [GBDT, indications only], [0.556±0.014], [0.595±0.017], [0.532±0.024], [0.677±0.015], [0.052±0.007],
  [warm], [GBDT, + contra. negatives], [0.625±0.011], [0.650±0.009], [0.630±0.023], [0.649±0.030], [0.042±0.005],
  [cold (Tanimoto)], [degree prior], [0.434], [0.567], [n/a], [0.500], [0.100],
  [cold (Tanimoto)], [GBDT, indications only], [0.445±0.012], [0.464±0.003], [n/a], [0.603±0.057], [0.099±0.004],
  [cold (Tanimoto)], [GBDT, + contra. negatives], [0.548±0.006], [0.546±0.032], [n/a], [0.629±0.011], [0.075±0.005],
  [cold (Tanimoto)], [KEGG signed paths], [0.570], [0.573], [n/a], [0.542 (support-limited)], [0.112]),
  caption: [Test partition, macro over diseases. GBDT: mean±sd of 3 seeds on a 150-disease / 1,500-drug subsample, pair-structure features only (non-DL sanity check). The KEGG baseline covers 82% of diseases and 33% of drugs on this split and uses no labels.])

_Warm-split polarity is a shortcut._ A prior that never looks at the disease and counts a drug's training indications reaches 0.944, degree matching leaves it at 0.967, and matching on the count removes it (0.522): warm polarity must be read with indication-count matching. _Contraindication negatives help, and the gain is real but not proof of interaction._ On cold drugs, where no label-count shortcut exists, the indications-only model is below chance (0.445) and contraindication negatives lift it to 0.548 (degree-matched 0.464 to 0.546), reducing Harm\@10 from 0.099 to 0.075 at a Hits\@10 cost (0.127 to 0.110, within about one SD). On the warm split they raise indication-matched polarity from 0.532 to 0.630 but _lower_ within-drug polarity (0.677 to 0.649, within one SD): the lift is visible in every drug-covariate-matched metric yet not in the strictest control, consistent with part of it being a drug-level propensity. Adding the training contraindication count as a feature is a leaky variant (every explicit negative has count at least 1 by construction); it is reported separately in the results table and raises warm contraindication-count-matched polarity from 0.628 to 0.669. The signed KEGG path baseline, which uses no labels, reaches 0.570 on cold drugs (0.573 degree-matched) but 0.494 on the warm split, so explicit sign composition helps modestly and only where embeddings have nothing to memorise.

= Methods under test
_Backbones_: RotatE and ComplEx (pure PyTorch). _Negative-sampling grid_: uniform; contraindication-mixed with fraction $alpha$, static or dynamic, applied globally or inside the indication stream only; degree-based and PU-style negatives. _Decoupled curriculum loss_: $L = L_"BG" + lambda_"IND" L_"IND" + lambda_"CONTRA" L_"CONTRA"$ with a curriculum on $alpha(t)$ inside $L_"IND"$ only, so the large background stream cannot drown the label streams. _Inductive two-tower_: fingerprint plus signed target-action tower for drugs, gene tower for diseases, IND and CONTRA heads. The promotion rule and the gate that decides whether the curriculum loss is a method contribution are fixed in code before results exist: it must beat joint negatives by 0.01 on within-drug polarity without lowering degree-matched polarity (or cut Harm\@10 by 0.01), keep Hits\@10 within 0.02 and win in two of three seeds; selection uses the calibration partition only.

= Results on the deep models
_Does the Phase 1 harm-aware result replicate?_ Phase 1 found that training with known contraindications as hard negatives raised polarity AUROC from 0.441 to 0.686 but collapsed Hits\@10 from 0.061 to 0.001 (one seed, 20 epochs, a different split and benchmark). The grid contains the closest controlled equivalent: RotatE on the cold-drug (Tanimoto) split of the frozen v2.0 build, with 50% of the negatives drawn from known contraindications and applied to every batch (`anchor_global_a0.50`), against uniform negatives.

#figure(table(columns: 7, align: center,
  [run], [benchmark / seeds], [Hits\@10], [polarity], [matched: degree], [within-drug], [Harm\@10],
  [Phase 1, plain], [v1 / 1], [0.061], [0.441], [n/a], [n/a], [0.081],
  [Phase 1, harm-aware], [v1 / 1], [0.001], [0.686], [n/a], [n/a], [0.001],
  [uniform negatives], [v2.0 / 1], [0.060], [0.512], [0.617], [0.608], [0.093],
  [50% contraindication negatives, global], [v2.0 / 3], [0.061±0.004], [0.514±0.006], [0.603±0.018], [0.796±0.023], [0.071±0.005]),
  caption: [Phase 1 versus the v2.0 equivalent. Phase 1 rows: `archive/phase1/results/master_table.md` (Tier 1, test, 20 epochs). v2.0 rows: `results/pilot/neg_sampling_grid/stage1` (uniform, one seed) and `stage2` (mean±sd over 3 seeds); dim 128, 15 epochs. The two benchmarks differ (splits, matching, training budget), so this is a replication check, not a like-for-like comparison. Phase 1 had no matched or within-drug metrics.])

Neither Phase 1 effect appears on v2.0: polarity moves from 0.512 to 0.514 and Hits\@10 does not collapse. Two points keep this from being a clean refutation. The within-drug score rises from 0.608 to 0.796, the one strict control that moves (the uniform run is a single seed, so its spread is unknown), so contraindication negatives may teach something drug-specific that the overall metric hides. And the runs are short (most cells were still improving at epoch 15), so a larger gain after longer training cannot be ruled out.

#todo[Table: grid cells x {Hits\@10, polarity, matched polarity, within-drug, Harm\@10}, 3 seeds, cold-drug split, from results/pilot/neg_sampling_grid, plus the decision-gate verdict.]
#todo[Two-tower variants on cold splits; heads ablation; diagnostics (norm vs degree, score vs contraindication count, polarity drift).]
#todo[TxGNN reference row via polarity.eval.cli, with the PrimeKG leakage caveat.]
#todo[LLM probe: three models x six context regimes x three templates. Phase 1 evidence on 164 diseases: signed beat shuffled by +0.097 (CI 0.036 to 0.162) and random text by +0.127, but not zero-shot (+0.053, CI -0.001 to 0.111) or undirected (+0.039).]

= Prospective validation
Open Targets `drug_warning` releases 25.03 and 26.06 give 92 drugs newly withdrawn and 59 newly given a boxed warning that the benchmark did not already flag. Propagated by the benchmark's target-overlap rule they yield 6,908 future-harm (drug, disease) pairs. Each is paired with up to five controls: same disease, a drug whose log2 degree is within 1, sharing a pharmacological target with the disease's indicated drugs (so equally plausible), and unflagged in either snapshot or the benchmark. With _random_ controls every model "detects" future harm (AUROC 0.40 for a model that only measures plausibility), which is why plausibility-matched controls are required.

#figure(table(columns: 4, align: center,
  [model], [harm AUROC (95% CI, drug-clustered)], [matched in degree bins], [paired acc.],
  [GBDT, indications only], [0.502 (0.487--0.522)], [0.509], [0.482],
  [GBDT, + contra. negatives], [0.501 (0.486--0.520)], [0.507], [0.491],
  [degree prior], [0.477 (0.449--0.492)], [0.565], [0.413],
  [contraindication-count prior], [0.490 (0.385--0.623)], [0.498], [0.502]),
  caption: [Does a model trained on the earlier snapshot score newly harmful pairs below matched controls? 0.5 = no. The CI resamples the 151 flagged drugs.])

None of the CPU models flags future harm: all intervals contain 0.5 except the degree prior, which ranks future-harm pairs slightly _higher_. The labels are drug-level flags, so a pair-level model has little pair-specific signal to find, and the window is 15 months. #todo[Deep-model rows via polarity.experiments.prospective\_models.]

= Limitations
Synthetic evidence shows sufficiency, not occurrence. Labels are database-derived and partly same-source; clinical validation is not done. Harm tiers are heterogeneous (drug-level flags propagated by target overlap versus disease-specific contraindications); per-tier results are required. The tabular rows are CPU subsamples on 150 diseases and are not headline results. The within-drug control needs drugs that appear in both roles and identical candidate support. The prospective window is short, defined at drug level, and its 151 flagged drugs bound the achievable precision. SIDEKICK and WITHDRAWN tables were not obtained. #todo[budget-limited grid, number of seeds, anything that fails.]

= Reproducibility and anonymity
Every CPU number above is produced by a module in `polarity` with a `make v2-*` target and tests; the GPU runs are listed in an ordered runbook with a fixed decision rule. Data sources: OptimusKG v3.2, DrugCentral (CC-BY-SA), SIDER 4.1 (CC-BY-NC-SA), KEGG (academic use), Open Targets (CC0). Code is released through an anonymised archive at submission.

#bibliography("refs.bib", style: "ieee")
