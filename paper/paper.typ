// Build from the repository root (the paper reads results/ directly):
//   typst compile --root . paper/paper.typ paper/paper.pdf
//   or: python -m typst  (see paper/README.md)
//
// Every number in the results table is read from results/eval_all_tier1.csv at compile time.
// The conformal safety filter is not part of this version; its outline is kept in a comment below.

#set document(title: "Cure or Cause? Polarity Blindness in Biomedical KG Drug Repurposing", author: ("Danish Munib", "Abdur Rehman Shafique", "Mohammad Taimoor Asad"))
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.4cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10pt)
#set par(justify: true, leading: 0.62em, spacing: 0.9em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set text(size: 12pt)
#show heading.where(level: 1): it => block(above: 1.3em, below: 0.7em, it)
#show heading.where(level: 2): set text(size: 10.5pt)
#show figure.caption: set text(size: 8.5pt)
#show link: set text(fill: rgb("#1f4e8c"))

// ---------- results helpers: read the evaluation CSV, no hand-copied numbers ----------
#let rows = csv("/results/eval_all_tier1.csv").slice(1)
#let pick(m, k) = rows.find(r => r.at(0) == m and r.at(2) == "overall" and r.at(4) == "normalized_recovery" and r.at(5) == k)
#let f3(x) = {
  let n = int(calc.round(x * 1000))
  let s = str(n)
  while s.len() < 3 { s = "0" + s }
  "0." + s
}
#let cell(m, k) = {
  let r = pick(m, k)
  [#f3(float(r.at(6))) #text(size: 7.5pt, fill: luma(100))[(#f3(float(r.at(7)))--#f3(float(r.at(8))))]]
}
#let llm = csv("/results/eval_llm_probe_tier1.csv").slice(1)
#let lpick(m, k) = llm.find(r => r.at(0) == m and r.at(2) == "overall" and r.at(4) == "normalized_recovery" and r.at(5) == k)
#let lcell(m, k) = {
  let r = lpick(m, k)
  [#f3(float(r.at(6))) #text(size: 6.5pt, fill: luma(110))[(#f3(float(r.at(7)))--#f3(float(r.at(8))))]]
}
#let cs = csv("/results/common_support.csv").slice(1)
#let sf(x) = (if x < 0 { "\u{2212}" } else { "+" }) + f3(calc.abs(x))
#let cov(m) = [#calc.round(float(pick(m, "hits_at_10").at(12)) * 100, digits: 0)%]

// ---------- title ----------
#align(center)[
  #text(size: 17pt, weight: "bold")[Cure or Cause?] \
  #v(2pt)
  #text(size: 12.5pt, weight: "bold")[Auditing and Mitigating Polarity Blindness in \ Biomedical Knowledge-Graph Drug Repurposing]
  #v(8pt)
  #text(size: 10.5pt)[Danish Munib, Abdur Rehman Shafique, Mohammad Taimoor Asad] \
  #text(size: 9.5pt)[December 2026]
]
#v(6pt)

#block(inset: (x: 1.2cm))[
  *Abstract.* Computational drug repurposing ranks already-approved drugs for a new disease. Models are judged by whether known treatments land near the top (Hits\@10), but a drug that sits close to a disease in a knowledge graph may *cause* or be *contraindicated* in that disease. We call this *polarity blindness*. We build a leakage-safe benchmark on OptimusKG v3.2 with 187 held-out test diseases, and measure how often graph heuristics, a pretrained graph neural network (TxGNN) and trained knowledge-graph embeddings (RotatE) put harmful drugs on the same side as benefit drugs. Standard embeddings that ignore edge sign or treat indication and contraindication alike rank harmful drugs _above_ beneficial ones (polarity AUROC 0.43--0.455 in a single-seed run). A harm-aware variant, trained with known contraindications as hard negatives, reaches 0.69 but stops retrieving true treatments, so in our configuration fixing polarity cost retrieval. On the same matched pairs, a prompted language model (Qwen3-8B) and TxGNN separate benefit from harm far better than any trained embedding or heuristic, but giving the language model graph context shows no detectable benefit, and irrelevant text of the same length hurts.
]

= Introduction <sec:intro>

*Domain.* Developing a new drug takes about a decade and billions of dollars @pushpakom2019. _Drug repurposing_ asks a cheaper question: is there an approved drug that would also help in a different disease? Sildenafil (angina to erectile dysfunction) and thalidomide (morning sickness to multiple myeloma) are the textbook successes @pushpakom2019. Modern pipelines store biomedical facts in a _knowledge graph_ (KG), a network whose nodes are drugs, diseases, genes and phenotypes and whose typed edges say how they relate @himmelstein2017 @chandak2023. A model reads this graph and returns, for each disease, a ranked list of candidate drugs that humans then validate.

*Problem.* The top of that list matters for safety as much as for recall. Consider haloperidol and Parkinson's disease. Haloperidol blocks the dopamine receptor DRD2, which is also linked to Parkinson's, so the two are only two steps apart in the graph. Yet haloperidol _induces_ parkinsonism and is explicitly contraindicated (@fig:toy). A model that equates "close in the graph" with "therapeutic" will rank it highly. We call this failure *polarity blindness*: the model sees that a drug is connected to a disease, but not whether the connection helps or hurts.

#figure(
  block(width: 100%, inset: 6pt, stroke: 0.5pt + luma(180), radius: 3pt)[
    #set text(size: 8.5pt)
    #set par(justify: false)
    *Levodopa* #sym.arrow.r.long _INDICATION_ #sym.arrow.r.long *Parkinson's* #h(6pt) #text(fill: rgb("#2a7d46"))[(benefit)] \
    *Haloperidol* #sym.arrow.r.long _CONTRAINDICATION_ #sym.arrow.r.long *Parkinson's* #h(6pt) #text(fill: rgb("#b03a2e"))[(harm)] \
    *Haloperidol* #sym.arrow.r.long _ANTAGONIST_ #sym.arrow.r.long *DRD2* #sym.arrow.r.long _ASSOCIATED_WITH_ #sym.arrow.r.long *Parkinson's* \
    #text(fill: luma(90))[Through the gene, the harmful drug looks as "close" as a genuine treatment.]
  ],
  caption: [Polarity blindness in one example. Ignoring edge type, the harmful drug is as close to the disease as the helpful one.],
) <fig:toy>

*Why existing solutions fall short.* Three gaps motivate this work.
(1) _Evaluation:_ link-prediction benchmarks report Hits\@k, which checks whether known treatments are recovered but never what harmful drugs sit beside them. A model can score well and still be unsafe.
(2) _Models:_ topological heuristics @guney2016, relation-agnostic embeddings @bordes2013 @sun2019 and models evaluated only on how well they recover "treats" links do not test sign, and adding graph context to a language model can even hurt: for Parkinson's disease, an association-only knowledge graph degraded Qwen3-8B's drug ranking @lam2026.
(3) _Scale and leakage:_ pretrained systems such as TxGNN @huang2024 were trained on the same public graph used to test them, so structural overlap with the test set is hard to rule out, and harm has not been audited across hundreds of diseases.

*What we do.* We make four contributions.
+ A *leakage-safe benchmark* on OptimusKG v3.2 with per-disease benefit and harm sets, chemistry-aware splits, and a degree-matched probe that asks the model to separate a helpful from a harmful drug of equal popularity (@sec:bench).
+ A *controlled deep-learning ablation* of knowledge-graph embeddings in which each step changes exactly one factor: edge sign, then harm-aware training (@sec:dl).
+ An *audit* of heuristics, pretrained TxGNN and trained embeddings on harm-aware metrics that sit alongside Hits\@10 (@sec:results).
+ A *same-support comparison* of all systems, including a prompted language model, on identical matched pairs, plus an account of what fixing polarity costs, including a trade-off we did not anticipate.

= Literature Synthesis and Novelty <sec:related>

== What the literature offers, and where it stops <sec:lit>

Work on computational repurposing falls into five lines (@tab:lit). _Resources:_ Hetionet integrated 29 public datasets @himmelstein2017, PrimeKG added disease-centric precision-medicine data @chandak2023, and OptimusKG @vittor2026 is a more recent multimodal graph. All of them store typed drug--disease edges, including contraindications, so the information needed to audit harm exists. _Heuristics:_ network proximity scores a drug by the graph distance between its targets and a disease's genes @guney2016. It needs no training and is a strong baseline, but it is blind to edge type by construction. _Embeddings:_ TransE @bordes2013 and RotatE @sun2019 learn a vector per node and relation, and are trained with uniform corrupted triples through libraries such as PyKEEN @ali2021; how a relation's _sign_ and harm-aware negatives change what such a model ranks is not usually isolated. _Pretrained graph networks:_ TxGNN is pretrained on PrimeKG and predicts indications and contraindications zero-shot @huang2024, which makes it the natural external reference, but its pretraining graph overlaps the graph a benchmark on that family would use. _Language models:_ prompting a language model with serialized graph context is attractive, and a recent workshop study reports that an association-only graph degraded Qwen3-8B's ranking for one disease @lam2026. Finally, _conformal risk control_ gives distribution-free guarantees on a bounded loss @angelopoulos2024 and is a natural post-hoc safeguard, which we leave to future work.

#figure(
  placement: top,
  scope: "parent",
  {
    set text(size: 8.5pt)
    table(columns: (auto, 1.1fr, 1.1fr, 1.5fr), align: (left, left, left, left), stroke: 0.4pt + luma(170), inset: 4pt,
      table.header[*Line of work*][*Representative*][*What it gives*][*Gap for our question*],
      [Resources], [Hetionet, PrimeKG, OptimusKG @himmelstein2017 @chandak2023 @vittor2026], [typed drug--disease edges incl. contraindication], [evaluation usually targets indication recovery, not harm at the top of a list],
      [Heuristics], [network proximity @guney2016], [training-free, strong], [sign-blind by construction],
      [Embeddings], [TransE, RotatE, PyKEEN @bordes2013 @sun2019 @ali2021], [learned node and relation vectors], [sign and harm-aware training not isolated in a controlled ablation],
      [Pretrained GNN], [TxGNN @huang2024], [zero-shot indication and contraindication predictions], [pretraining graph overlaps a benchmark on that graph family],
      [LLM + KG context], [@lam2026], [evidence of degradation on one disease], [no degree-matched controls across hundreds of diseases],
      [Risk control], [CRC @angelopoulos2024], [finite-sample guarantee for bounded loss], [not applied in this version],
    )
  },
  caption: [Literature synthesis: what each line of work provides and the gap relevant to polarity.],
) <tab:lit>

== Novelty <sec:novelty>

To our knowledge (we did not run an exhaustive search), no prior study combines the following, and each piece is a deliberate contribution rather than a new model:
+ *A polarity-aware audit rather than a new predictor.* The models we test already exist. The contribution is the question: how often does the top of a ranking contain contraindicated drugs, and does ranking benefit above harm survive once popularity is controlled?
+ *A leakage-safe, popularity-controlled benchmark.* Analogue-aware splits, stripped test labels and degree-matched benefit/harm pairs remove two shortcuts that inflate scores: look-alike drugs and drug popularity (a degree-only score already reaches 0.54 matched accuracy).
+ *A controlled ablation that separates representation from supervision.* The four embedding modes change exactly one factor at a time (@tab:modes), so a polarity gain can be attributed to edge sign or to harm-aware training rather than to a confounded change.
+ *A single comparison across paradigms.* Heuristics, a pretrained graph network, trained embeddings and a prompted language model, including length-matched and shuffled controls, are scored on the same matched pairs (@tab:common).

What is _not_ novel: RotatE, hard-negative training, conformal risk control and LLM prompting are established; we use them as instruments.

= Benchmark <sec:bench>

*Data.* OptimusKG v3.2 @vittor2026 (largest connected component) has 191,737 nodes and 21.8 M edges. We keep the drug-centric subgraph with 95,896 nodes and 2.9 M edges.

*Ground truth.* For each disease $d$ the _benefit set_ $B_d$ holds its approved indications. The _harm set_ $H_d$ has three tiers, designed to be reported separately. *Tier 1* is the headline: drugs with an explicit `CONTRAINDICATION` edge to $d$ (11,379 edges, 396 diseases that also have benefit drugs). *Tier 2* is withdrawn or black-box-warning drugs that share at least two pharmacological targets with the disease's benefit drugs. *Tier 3* is phenotype overlap and is exploratory only (936 pairs, 32 diseases). Tier 1 is the only harm label used for the results below; Tiers 2 and 3 are constructed but not evaluated here. Pairs listed as both benefit and harm (339) are removed from both.

*Leakage-safe splits.* Near-identical drugs would let a model "see" test drugs through their analogues. We therefore link any two drugs whose Morgan fingerprints @rogers2010 have Tanimoto similarity of at least 0.60, or that are parent and child in the drug hierarchy, and assign whole connected clusters to train (about 60%), calibration (20%) or test (20%). All drug--disease edges of calibration and test drugs are stripped from the training graph, and an automated check confirms that no test drug is within 0.60 similarity of a training drug and that none carries a drug--disease edge. The test split has 2,423 candidate drugs and 187 diseases with both benefit and Tier 1 harm drugs.

*Matched-pair probe.* Popular drugs are simply ranked higher, so a model could look "safe" by favouring obscure drugs. For each harm drug we pick a benefit drug of the same disease with graph degree within a factor of about two (preferring one that shares a target) and ask whether the model scores the benefit drug higher. This yields 1,556 pairs across 164 diseases.

*Metrics.* All are averaged over diseases with 95% bootstrap intervals over diseases. *Hits\@10* is the conventional recall of known benefit drugs. *Polarity AUROC* is the probability that a benefit drug outscores a harm drug of the same disease; 0.5 means no sign information and below 0.5 means harm drugs rank higher. *Harm\@10* is the share of the top 10 that are Tier 1 harm drugs. *Matched-pair accuracy* is the fraction of matched pairs where the benefit drug wins (chance 0.5). Models are scored on their own predictions and we report coverage, because TxGNN and our embeddings cannot score every drug (@sec:setup).

= Methods <sec:methods>

== Systems audited
We compare four families of increasing capacity (@tab:systems). The first is training-free, the second is a published pretrained model, and the third and fourth are trained or prompted by us under the benchmark's splits.

#figure(
  table(columns: (auto, 1fr, auto), align: (left, left, left), stroke: 0.4pt + luma(170), inset: 4pt,
    table.header[*Arm*][*System*][*Training*],
    [S1], [Graph heuristics: degree prior, network proximity @guney2016, 2-hop path count], [none],
    [S2], [TxGNN pretrained logits @huang2024 (reference only; see limitations)], [pretrained on PrimeKG],
    [S3], [RotatE knowledge-graph embeddings @sun2019 in four polarity modes (@tab:modes)], [trained on our training graph],
    [S4--5], [Qwen3-8B @yang2025, zero-shot and with serialized KG context in five regimes], [none (prompting)],
  ),
  caption: [Audited systems.],
) <tab:systems>

== The deep-learning core: a controlled polarity ablation of KG embeddings <sec:dl>

*Model.* We train RotatE @sun2019 through PyKEEN @ali2021 with 200-dimensional embeddings. Each entity $e$ is a complex vector and each relation $r$ is a rotation, $bold(r) in CC^d$ with $|r_i| = 1$. A triple $(h, r, t)$ is scored by how close the rotated head lands to the tail,
$ f(h, r, t) = -norm(bold(h) circle.small bold(r) - bold(t)), $
and the network is trained to give true triples higher scores than corrupted ones (negative sampling). We score the query "does drug $u$ treat disease $d$?" as the triple $(u, #[`DRG-DIS:INDICATION`], d)$ and rank the candidate drugs by this score. The same graph, optimizer, batch size (2,048) and number of epochs are used in every mode, so only the factors in @tab:modes differ.

*Ablation design.* The modes are ordered so that each adjacent comparison changes exactly one thing.

#figure(
  table(columns: (auto, auto, auto, auto), align: (left, left, left, left), stroke: 0.4pt + luma(170), inset: 4pt,
    table.header[*Mode*][*Drug--gene relations*][*Indication / contraindication*][*Negatives*],
    [`blind`], [collapsed], [merged into one relation], [uniform],
    [`undirected`], [collapsed], [two separate relations], [uniform],
    [`typed`], [full (agonist, antagonist, inhibitor, ...)], [two separate relations], [uniform],
    [`harm_aware`], [full], [two separate relations], [uniform + train-drug contraindications as hard negatives],
  ),
  caption: [KGE polarity ablation. `blind`$arrow.r$`undirected` tests whether contraindications are distinguishable at all; `undirected`$arrow.r$`typed` tests target sign; `typed`$arrow.r$`harm_aware` tests harm-aware training.],
) <tab:modes>

*Harm-aware training.* In `harm_aware`, half of each batch's corrupted triples (a tunable fraction) are replaced by _known_ contraindications of training drugs: if drug $u$ is contraindicated in disease $d$, the pair $(u, #[`INDICATION`], d)$ is used as a negative. The model is thereby told explicitly that "connected through a contraindication" does not mean "treats". These pairs come from training drugs only, so no test-drug label reaches the model. We stop early on a validation split if the loss plateaus and train one seed (42) for 20 epochs per mode on a single Colab T4 GPU.

*Why this design.* If sign information in the graph were enough, `typed` would beat `undirected`. If the model must be _taught_ to distrust connection, only `harm_aware` would improve. The contrasts therefore separate representation from supervision.

== In-context language-model arm
Qwen3-8B @yang2025 (4-bit `Q4_K_M`, thinking off, temperature 0) scores a (disease, drug) pair by $log P("Yes") - log P("No")$ with no gradient updates. The probe scores the two drugs of every matched pair in separate prompts (2,263 prompts per regime; 2,048-token context, seed 42 for the two controls, exact-name phenotype mask on). We compare zero-shot prompting with four graph-context regimes: `undirected` (edge types stripped), `signed` (agonist/antagonist and safety flags kept, drug--disease edges removed), `shuffled` (a degree-preserving corrupted control) and `randomtext` (length-matched irrelevant text, to separate "graph content hurts" from "any extra tokens hurt"). To avoid a label leak, a drug--phenotype--disease path is dropped when the phenotype has the same name as the queried disease; we report results with and without the pairs that still keep a related-phenotype path.

= Experimental Setup <sec:setup>
Trained embeddings and TxGNN cannot score every drug. After dropping drug--drug edges (which can encode indications) our embeddings cover 187 of 187 test diseases but only 1,406 of 2,423 candidate drugs (58%); 1,535 of the 1,556 matched pairs have both drugs covered. TxGNN, mapped to our identifiers, covers 156 diseases and 1,165 drugs (48%). Absent drugs are never scored as zero; they are left out and reported as coverage. Because supports differ, *Harm\@10 is only comparable within one model's candidate set*; matched-pair accuracy and polarity AUROC are the fairer cross-model comparisons. We use PyKEEN @ali2021 for embeddings, a streaming reader for the 3.6 GB TxGNN prediction file so that it fits in 12 GB of memory, and fixed seed 42 for splits and bootstrap.

= Design Decisions and Engineering Trade-offs <sec:design>

@tab:design lists the choices that shaped the results, the alternative we rejected, and what each choice cost.

#figure(
  placement: top,
  scope: "parent",
  {
    set text(size: 8pt)
    table(columns: (1.15fr, 1.1fr, 1.6fr, 1.6fr), align: (left, left, left, left), stroke: 0.4pt + luma(170), inset: 3.5pt,
      table.header[*Decision*][*Alternative*][*Why we chose it*][*Cost accepted*],
      [Tier 1 (explicit `CONTRAINDICATION` edge) is the headline harm label], [Tier 2 or 3 as headline], [a curated database flag, not derived from features a model can see], [labels are incomplete, so Harm\@k is a lower bound; only 396 diseases],
      [Split by similarity cluster (Tanimoto $>=$ 0.60 or parent--child)], [random drug split], [guarantees no test drug is within 0.60 of a training drug], [fewer analogues to learn from; structure-less drugs stay in train],
      [Strip all drug--disease edges of calibration and test drugs], [keep them], [no test label can leak into any model or prompt], [test drugs are cold-start: only gene and phenotype edges remain],
      [Drop drug--drug edges for embeddings], [keep them], [they may encode indication-like relations, so they are a leakage risk], [only 58% of candidate drugs can be scored],
      [Match benefit and harm drugs by degree (within about 2x)], [random pairs], [removes the popularity shortcut], [harm drugs without a close-degree partner are left out],
      [Mask exact-name phenotype paths for graph context], [strip all drug--phenotype contraindications], [keeps genuine related-phenotype evidence], [a small residual path remains (4.6% of Tier 1 pairs), so we report with and without it],
      [Harm-aware negatives for half of each batch], [uniform negatives only], [direct supervision that connection through a contraindication is not benefit], [retrieval collapse; fraction and length not tuned],
      [4-bit Qwen3-8B on a 6 GB laptop GPU, probe on matched pairs only], [full-pool ranking, larger model], [2,263 prompts per regime took about 3.5 hours for five regimes], [no Hits\@10 or Harm\@10 for the LLM; one small model],
      [Streaming reader for the 3.6 GB TxGNN file], [a larger-memory machine], [runs on a free 12 GB runtime], [extra engineering; reader is specific to this file layout],
      [Compare on the same matched pairs], [each system on its own coverage], [fair across different drug sets], [only 1,132 pairs and 120 diseases remain],
      [One seed, 20 epochs per embedding mode], [three seeds, longer training], [fit the time budget], [no training-variance interval; loss still falling],
    )
  },
  caption: [Design decisions and the engineering trade-offs they imply.],
) <tab:design>

Two trade-offs matter most for interpreting the results. First, safety and coverage pull in opposite directions: removing drug--drug edges and test labels protects against leakage but leaves the embeddings able to score only 58% of drugs, which is why we compare systems on shared pairs rather than on shared leaderboards. Second, supervision and retrieval pull apart: the only mode that learns polarity does so by pushing away risky-looking drugs, including real treatments.

= Results <sec:results>

@tab:main gives the main comparison on Tier 1 and @fig:scatter plots retrieval against polarity.

#figure(
  placement: top,
  scope: "parent",
  {
    set text(size: 9pt)
    let order = (
      ("Degree prior (S1)", "degree_prior"),
      ("Network proximity (S1)", "network_proximity"),
      ("Path count (S1)", "pathcount_2hop"),
      ("TxGNN (S2, contaminated)", "txgnn_explorer_full_graph"),
      ("RotatE blind (S3)", "kge_blind_s42"),
      ("RotatE undirected (S3)", "kge_undirected_s42"),
      ("RotatE typed (S3)", "kge_typed_s42"),
      ("RotatE harm-aware (S3)", "kge_harm_aware_s42"),
    )
    table(columns: (auto, auto, 1fr, 1fr, 1fr, 1fr), align: (left, right, right, right, right, right),
      stroke: 0.4pt + luma(170), inset: 4.5pt,
      table.header[*System*][*Cov.*][*Hits\@10* #sym.arrow.t][*Pol. AUROC* #sym.arrow.t][*Harm\@10* #sym.arrow.b][*Matched acc.* #sym.arrow.t],
      ..for (name, key) in order {
        (name, cov(key), cell(key, "hits_at_10"), cell(key, "polarity_auroc"), cell(key, "harm_at_10"), cell(key, "matched_pair_acc"))
      },
    )
  },
  caption: [Tier 1 results on the test split (mean, 95% bootstrap interval in brackets; Cov. = share of the 187 test diseases scored; this is disease coverage, while drug coverage is lower (58% for the embeddings, 48% for TxGNN, @sec:setup). Each row uses its own scored pairs, so rows are not on one common support; @tab:common is. Chance polarity AUROC and matched accuracy are 0.5). Embeddings: single seed, 20 epochs, loss still falling. TxGNN was pretrained on the graph family used for testing, so it is a reference rather than a fair competitor. Harm\@10 is not comparable across rows with different candidate sets.],
) <tab:main>

*Polarity blindness appears in our trained embeddings.* The three embeddings that do not receive harm supervision (`blind`, `undirected`, `typed`) have polarity AUROC below 0.5 and matched-pair accuracy near chance; their intervals overlap, so we cannot rank them. They rank contraindicated drugs _above_ beneficial ones of similar popularity, and they have the highest Harm\@10 of all systems. Preserving edge direction on drug--gene edges (`typed`) did not help in our runs, suggesting that sign information present in the graph is not enough on its own.

*Explicit harm supervision raises polarity but breaks retrieval.* `harm_aware` raises polarity AUROC to about 0.69 and matched accuracy to 0.63, but its Hits\@10 collapses to almost zero. It has learned to push away anything that looks risky, including real treatments. We did not anticipate this trade-off. Longer training or a smaller hard-negative fraction may soften it, but we have not tested that, so we report it as a limitation of this configuration rather than evidence against harm-aware training in general.

*Hits\@10 and polarity are separate axes.* `harm_aware` has the worst Hits\@10 yet a high polarity AUROC, while path count recovers far more treatments (Hits\@10 about 0.10) with a lower polarity AUROC (@fig:scatter). A leaderboard sorted by Hits\@10 alone would rank these systems in the opposite order to a safety-aware one.

*Simple graph signals are competitive.* Path count and network proximity reach polarity AUROC near 0.6 without any training, and path count matches `harm_aware` on matched accuracy while keeping Hits\@10 near 0.1. TxGNN scores highest on polarity AUROC (about 0.72) and Hits\@10 (about 0.12) but covers fewer diseases and drugs, and its pretraining on the PrimeKG family could overlap with our test set.

*The headline does not hinge on label-restating paths.* A phenotype path from a contraindicated drug to the queried disease can restate the label. After masking exact-name matches, we also removed every pair that keeps such a path and re-ran all systems. No polarity AUROC, matched accuracy or Harm\@10 changed by more than about 0.02, and the pattern across systems is unchanged (see the repository).

#figure(
  image("/results/figures/fig_hits_vs_polarity.png", width: 82%),
  caption: [Retrieval (Hits\@10) against polarity AUROC, with 95% bootstrap intervals. Points below the dashed line rank harm drugs above benefit drugs.],
) <fig:scatter>

#figure(
  image("/results/figures/fig_harm_and_matched_acc.png", width: 100%),
  caption: [Harm\@10 (left, lower is better) and matched-pair accuracy (right, dashed line = chance) per system, with 95% bootstrap intervals.],
) <fig:bars>

#figure(
  image("/results/figures/fig_kge_loss.png", width: 60%),
  caption: [Training loss of the four embedding modes (log scale). Loss was still decreasing at epoch 20.],
) <fig:loss>

== Does graph context help a language model? <sec:llm>

@tab:llm compares the five prompting regimes on the matched pairs.

#figure(
  {
    set text(size: 8.5pt)
    let order = (
      ("Zero-shot (no context)", "qwen3_8b_zeroshot"),
      ("KG undirected", "qwen3_8b_undirected"),
      ("KG signed", "qwen3_8b_signed"),
      ("KG shuffled (control)", "qwen3_8b_shuffled"),
      ("Random text (control)", "qwen3_8b_randomtext"),
    )
    table(columns: (auto, 1fr, 1fr), align: (left, right, right), stroke: 0.4pt + luma(170), inset: 4pt,
      table.header[*Qwen3-8B regime*][*Polarity AUROC* #sym.arrow.t][*Matched acc.* #sym.arrow.t],
      ..for (name, key) in order { (name, lcell(key, "polarity_auroc"), lcell(key, "matched_pair_acc")) },
    )
  },
  caption: [Language-model regimes on the Tier 1 matched pairs (164 of 187 test diseases have a pair; mean with 95% bootstrap interval). The probe scores only the two drugs of each pair, so Hits\@10 and Harm\@10 are not defined for it.],
) <tab:llm>

Zero-shot Qwen3-8B already separates benefit from harm well above chance, but note that it may simply remember many contraindications from pre-training, and it sees real drug names, so this arm does not isolate graph reasoning. Signed graph context gives the highest scores, but its gain over zero-shot is small relative to the uncertainty (see @tab:common for a paired comparison). Undirected context did *not* lower matched-pair accuracy in our probe. This differs from the single-disease setting of @lam2026 (a different graph, task and prompt), so we do not claim to refute it. The length-matched random-text control is the clear loser, so extra tokens alone can hurt. A paired bootstrap over the 164 diseases with Benjamini--Hochberg correction (run after the main evaluation) refines this: signed context beats the shuffled-path control by +0.097 matched-pair accuracy (95% CI 0.036 to 0.162, adjusted p = 0.006) and the random-text control by +0.127, so the _sign_ carries information beyond the presence of graph text; it does not beat zero-shot (+0.053, CI #sym.minus 0.001 to 0.111) or undirected context (+0.039, CI #sym.minus 0.001 to 0.080), so we still cannot claim a benefit over a model's own prior knowledge.

*Same-support comparison.* The probe covers only matched-pair drugs, while TxGNN and the embeddings cover other subsets, so we also score every system on exactly the same pairs: those where all systems scored the disease and both drugs (@tab:common).

#figure(
  {
    set text(size: 8.5pt)
    let lab = (
      qwen3_8b_signed: "Qwen3-8B, KG signed", qwen3_8b_undirected: "Qwen3-8B, KG undirected", qwen3_8b_zeroshot: "Qwen3-8B, zero-shot",
      qwen3_8b_shuffled: "Qwen3-8B, KG shuffled", qwen3_8b_randomtext: "Qwen3-8B, random text",
      txgnn_explorer_full_graph: "TxGNN (contaminated)", pathcount_2hop: "Path count", kge_harm_aware_s42: "RotatE harm-aware",
      degree_prior: "Degree prior", kge_undirected_s42: "RotatE undirected", network_proximity: "Network proximity",
      kge_blind_s42: "RotatE blind", kge_typed_s42: "RotatE typed",
    )
    table(columns: (auto, 1fr, 1fr), align: (left, right, right), stroke: 0.4pt + luma(170), inset: 4pt,
      table.header[*System*][*Matched acc.* #sym.arrow.t][*Difference vs zero-shot*],
      ..for r in cs {
        (lab.at(r.at(0)),
         [#f3(float(r.at(3))) #text(size: 6.5pt, fill: luma(110))[(#f3(float(r.at(4)))--#f3(float(r.at(5))))]],
         if r.at(7) == "" { [reference] } else { [#sf(float(r.at(7))) #text(size: 6.5pt, fill: luma(110))[(#sf(float(r.at(8))) to #sf(float(r.at(9))))]] })
      },
    )
  },
  caption: [Matched-pair accuracy of every system on the *same* #cs.at(0).at(1) pairs (#cs.at(0).at(2) diseases), averaged over diseases with 95% disease-bootstrap intervals; the last column is a paired bootstrap difference against zero-shot Qwen3-8B. Pairs are limited by the system with the narrowest coverage (TxGNN).],
) <tab:common>

On identical pairs, the language-model regimes and TxGNN form the top group; trained embeddings and heuristics sit well below, with path count and `harm_aware` the best of those. Signed context is ahead of zero-shot by about five points, but the paired interval includes zero, so we do not claim that it helps. Random text is significantly worse than zero-shot. Excluding every pair that keeps a label-restating phenotype path moves no regime's matched accuracy by more than about 0.01. A caveat for interpretation: a zero-shot language model may already know many contraindications from pre-training, so its strength here is not purely graph reasoning.

/* ---------------------------------------------------------------------------------------------
   OUT OF SCOPE FOR THIS VERSION: post-hoc conformal safety filter. Not run.

== A conformal safety filter
A label-independent safety score is thresholded with conformal risk control @angelopoulos2024 so
that expected Harm@10 stays below alpha in {0.20, 0.10, 0.05}; report Hits@10 retained.
--------------------------------------------------------------------------------------------- */

= Limitations <sec:limits>
- *Ground truth is incomplete.* A missing harm edge does not mean a drug is safe, so Harm\@k is a lower bound. Some contraindications are conditional on dose or patient group. Our harm sets have *not* been clinically validated by an expert; the Tier 1 labels are database contraindication flags, and we only ran AI-assisted plausibility checks, which we do not present as expert review.
- *Partial coverage.* Embeddings score 58% of candidate drugs and TxGNN 48%; a different drug set could change the rankings.
- *TxGNN is contaminated.* It was pretrained on PrimeKG, whose edges overlap with ours, so we report it as a reference.
- *Single seed and short training.* Embedding runs use one seed and 20 epochs with loss still falling; intervals reflect disease sampling, not training variance.
- *Language-model arm.* A single model (Qwen3-8B, 4-bit) and prompt design; the probe covers only matched-pair drugs; zero-shot knowledge from pre-training is uncontrolled. The same-support comparison is limited to the pairs all systems cover.
- *Tier 3 is circular.* It is derived from the phenotype edges that some models read, so we do not use it for any claim here.
- *Harm-aware trade-off untuned.* We did not tune the hard-negative fraction or training length. Its near-zero Hits\@10 may be a training artifact of this configuration, which we did not test, and its polarity gain could partly reflect a prior on contraindication-prone drugs.
- *Cold-start setting.* Stripping test drugs' drug--disease edges makes every test drug cold-start. Real repurposing usually knows a drug's existing indications, so absolute numbers do not transfer directly.

= Conclusion <sec:conclusion>
Closeness in a biomedical knowledge graph is not evidence of benefit. On a leakage-safe benchmark, trained embeddings that ignore or merely encode edge sign rank harmful drugs above helpful ones, and Hits\@10 does not reveal this. Teaching the model about contraindications restores polarity but, in our configuration, at the cost of retrieval. Reporting polarity next to recall, with degree-matched controls, is a low-cost step toward safer repurposing benchmarks. A prompted language model and TxGNN separate benefit from harm best on identical pairs, yet graph context adds little for the language model and irrelevant text hurts it. A post-hoc conformal safety filter on top of these rankings is a natural next step.

= Reproducibility and Data Availability <sec:repro>

*Code.* All code, tests and step-by-step instructions are public at #link("https://github.com/dmunish/deep-learning")[github.com/dmunish/deep-learning]; the README lists the commands, in order, from raw data to every table and figure. The pipeline uses a fixed seed (42) and about 220 unit tests covering benchmark construction, metrics, baselines, embedding training, TxGNN export, language-model scoring and evaluation.

*Data.* The source graph, OptimusKG v3.2 @vittor2026, is public. The benchmark we derive from it (benefit and harm sets, drug splits, matched pairs and leak flags, all under 1 MB) is released in the repository, together with a manifest of SHA-256 hashes so that a copy can be verified. The larger training subgraph (about 100 MB) is rebuilt deterministically from the raw graph and the splits. Prediction files and result tables are also in the repository. The TxGNN predictions come from the authors' public release @huang2024, and Qwen3-8B @yang2025 is a public model. The tables in this paper are read directly from the result files when the paper is compiled.

#bibliography("refs.bib", style: "ieee", title: "References")
