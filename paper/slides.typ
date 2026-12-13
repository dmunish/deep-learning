// Slides. Build from the repository root:
//   python -c "import typst; typst.compile('paper/slides.typ', output='paper/slides.pdf', root='.')"
// Results are read from results/eval_all_tier1.csv at compile time (no hand-copied numbers).
// Sections with no results yet (LLM probe, conformal filter) are commented out with /* ... */.
// Do not write a slash followed by a star inside a comment: it opens a nested comment.

#set document(title: "Cure or Cause? Polarity Blindness in Drug Repurposing")
#set page(
  paper: "presentation-16-9", margin: (x: 1.7cm, top: 1.5cm, bottom: 1.4cm),
  footer: context text(size: 11pt, fill: luma(120))[Cure or Cause? #h(1fr) #counter(page).display()],
)
#set text(font: "New Computer Modern", size: 19pt)
#set par(leading: 0.6em, spacing: 0.9em, justify: false)
#set list(spacing: 0.85em, marker: text(fill: rgb("#1f4e8c"))[•])
#set enum(spacing: 0.85em)
#show link: set text(fill: rgb("#1f4e8c"))

#let blue = rgb("#1f4e8c")
#let green = rgb("#2a7d46")
#let red = rgb("#b03a2e")
#let grey = luma(105)

// one "= Title" per slide
#show heading.where(level: 1): it => {
  pagebreak(weak: true)
  block(below: 0.9em)[#text(size: 27pt, weight: "bold", fill: blue)[#it.body] #v(-4pt) #line(length: 100%, stroke: 1.2pt + blue)]
}
#show bibliography: set text(size: 10.5pt)

// ---------- results helpers ----------
#let rows = csv("/results/eval_all_tier1.csv").slice(1)
#let pick(m, k) = rows.find(r => r.at(0) == m and r.at(2) == "overall" and r.at(4) == "normalized_recovery" and r.at(5) == k)
#let f3(x) = {
  let n = int(calc.round(x * 1000))
  let s = str(n)
  while s.len() < 3 { s = "0" + s }
  "0." + s
}
#let val(m, k) = f3(float(pick(m, k).at(6)))
#let cell(m, k) = {
  let r = pick(m, k)
  [#f3(float(r.at(6))) #text(size: 11pt, fill: luma(110))[(#f3(float(r.at(7)))--#f3(float(r.at(8))))]]
}
#let llm = csv("/results/eval_llm_probe_tier1.csv").slice(1)
#let lpick(m, k) = llm.find(r => r.at(0) == m and r.at(2) == "overall" and r.at(4) == "normalized_recovery" and r.at(5) == k)
#let lcell(m, k) = {
  let r = lpick(m, k)
  [#f3(float(r.at(6))) #text(size: 11pt, fill: luma(110))[(#f3(float(r.at(7)))--#f3(float(r.at(8))))]]
}
#let cs = csv("/results/common_support.csv").slice(1)
#let sf(x) = (if x < 0 { "\u{2212}" } else { "+" }) + f3(calc.abs(x))
#let cov(m) = [#calc.round(float(pick(m, "hits_at_10").at(12)) * 100, digits: 0)%]

#let node(t, c: blue) = box(inset: (x: 9pt, y: 6pt), radius: 5pt, stroke: 1.2pt + c, fill: c.lighten(88%))[#text(size: 15pt, weight: "bold")[#t]]
#let edge(t, c: grey) = box(width: 100%, inset: (x: 3pt))[
  #align(center)[#text(size: 11pt, fill: c)[#t]]
  #v(-5pt)
  #grid(columns: (1fr, auto), align: horizon, line(length: 100%, stroke: 1.3pt + c), text(size: 11pt, fill: c)[#sym.triangle.filled.r])
]

// ============================== 1. title ==============================
#page(footer: none)[
  #v(2.6cm)
  #align(center)[
    #text(size: 40pt, weight: "bold", fill: blue)[Cure or Cause?] \
    #v(4pt)
    #text(size: 24pt)[Auditing and Mitigating Polarity Blindness in \ Biomedical Knowledge-Graph Drug Repurposing]
    #v(1.4cm)
    #text(size: 16pt)[Danish Munib (461050) #h(8pt) · #h(8pt) Abdur Rehman Shafique (453956) #h(8pt) · #h(8pt) Mohammad Taimoor Asad (458118)]
    #v(2pt)
    #text(size: 15pt, fill: grey)[December 2026]
  ]
]

// ============================== 2. domain ==============================
= The domain: drug repurposing

- A new drug takes about a decade and billions of dollars.
- *Repurposing* asks a cheaper question: does an _already approved_ drug help in a _different_ disease? @pushpakom2019
- Famous wins: *sildenafil* (angina #sym.arrow.r erectile dysfunction), *thalidomide* (morning sickness #sym.arrow.r multiple myeloma).
- Modern pipelines store biomedical facts in a *knowledge graph* and let a model rank drugs for each disease. Humans then check the top of the list. @himmelstein2017 @chandak2023

#v(0.6cm)
#align(center)[
  #node("Disease") #h(4pt) #sym.arrow.r.long #h(4pt) #box(inset: 8pt, stroke: 1pt + grey, radius: 4pt)[model reads the graph] #h(4pt) #sym.arrow.r.long #h(4pt) #node("Ranked drugs", c: green)
]

// ============================== 3. KG primer ==============================
= What is a knowledge graph?

#grid(columns: (1.15fr, 1fr), column-gutter: 1cm,
  [
    A typed network of biomedical facts:
    - *Nodes:* drugs, diseases, genes, phenotypes
    - *Edges:* typed relations (_indication_, _contraindication_, _targets_, ...)

    Models turn the graph into a ranking by counting paths (heuristics), learning vectors (embeddings) or passing messages along edges (graph networks).

    #v(2pt)
    We use *OptimusKG v3.2* @vittor2026: 191,737 nodes, 21.8 M edges.
  ],
  align(center + horizon)[
    #grid(columns: (3.7cm, 1fr, 3.7cm), row-gutter: 16pt, align: center + horizon,
      node("Levodopa", c: green), edge("INDICATION"), node("Parkinson's", c: rgb("#555")),
      node("Haloperidol", c: red), edge("CONTRAINDICATION", c: red), node("Parkinson's", c: rgb("#555")),
      node("Haloperidol", c: red), edge("ANTAGONIST"), node("DRD2"),
      node("DRD2"), edge("ASSOCIATED_WITH"), node("Parkinson's", c: rgb("#555")),
    )
  ],
)

// ============================== 4. the problem ==============================
= The problem: connected is not therapeutic

#grid(columns: (1.1fr, 1fr), column-gutter: 0.8cm,
  [
    Haloperidol is only *two hops* from Parkinson's disease through the gene DRD2.

    But it *causes* parkinsonism and is *contraindicated*.

    A model that reads closeness as promise will rank it near the top.

    #v(6pt)
    #block(inset: 10pt, radius: 5pt, fill: red.lighten(90%), stroke: 1pt + red)[
      *Polarity blindness:* the model sees _that_ a drug is connected to a disease, not whether the connection *helps* or *hurts*.
    ]
  ],
  [
    #set text(size: 17pt)
    *Why anyone should care*
    - A list that recovers known treatments on average can still put a harmful drug at rank 3.
    - Patients and trial budgets pay for that mistake.
    - Yet we only measure recall.
  ],
)

// ============================== 5. why existing falls short ==============================
= Why existing solutions fall short

#set text(size: 18.5pt)
+ *Evaluation.* Benchmarks report *Hits\@10*: do known treatments appear in the top 10? It never checks what _harmful_ drugs sit beside them.
+ *Models.* Heuristics @guney2016, plain embeddings @bordes2013 @sun2019 and single-score graph networks do not model sign. Even an LLM's drug ranking got *worse* with an association-only graph for Parkinson's disease @lam2026.
+ *Scale and leakage.* Pretrained systems such as TxGNN @huang2024 saw the public graph in training, and harm has not been audited across hundreds of diseases.

#v(6pt)
#block(inset: 10pt, radius: 5pt, fill: blue.lighten(90%))[
  *Our question:* does polarity blindness generalise, and does *teaching the model about harm* fix it, at what cost?
]

= Literature synthesis: what exists, where it stops

#set text(size: 13.5pt)
#table(columns: (auto, 1.2fr, 1.4fr), stroke: 0.5pt + luma(180), inset: 4.5pt, align: left,
  table.header[*Line of work*][*What it gives*][*Gap for our question*],
  [Graph resources \ Hetionet, PrimeKG, OptimusKG @himmelstein2017 @chandak2023 @vittor2026], [typed drug--disease edges, including contraindications], [evaluation targets indication recovery, not harm at the top of a list],
  [Network proximity @guney2016], [training-free, strong baseline], [blind to edge type by construction],
  [Embeddings: TransE, RotatE @bordes2013 @sun2019 @ali2021], [learned node and relation vectors], [sign and harm-aware training not isolated in a controlled ablation],
  [TxGNN @huang2024], [zero-shot indication and contraindication scores], [pretrained on PrimeKG, so a benchmark on that graph overlaps its training],
  [LLM with graph context @lam2026], [evidence of degradation on one disease], [no popularity-matched controls over hundreds of diseases],
  [Conformal risk control @angelopoulos2024], [finite-sample guarantee on a bounded loss], [future work here, not run],
)

// ============================== novelty ==============================
= What is new here

#set text(size: 19pt)
To our knowledge (no exhaustive search), nobody has combined these. Each is a *contribution of method, not a new model*:
+ *A polarity audit, not a new predictor.* Does the top of a ranking hold contraindicated drugs, and does benefit-above-harm survive once popularity is controlled?
+ *A leakage-safe, popularity-matched benchmark.* Analogue-aware splits, stripped test labels, degree-matched pairs.
+ *A one-factor-at-a-time ablation* that separates representation (sign) from supervision (harm-aware negatives).
+ *One comparison across paradigms:* heuristics, pretrained GNN, trained embeddings, prompted LLM, on the same pairs.

#v(4pt)
#text(size: 15pt, fill: grey)[Not new: RotatE, hard negatives, conformal risk control, LLM prompting. We use them as instruments.]

// ============================== 6. benchmark ==============================
= Our benchmark: ground truth

#set text(size: 17.5pt)
#grid(columns: (1.2fr, 1fr), column-gutter: 0.8cm,
  [
    For every disease $d$:
    - *Benefit set* $B_d$: approved indications.
    - *Harm set* $H_d$, three tiers, reported separately:
      - *Tier 1 (headline):* explicit `CONTRAINDICATION` edge. 11,379 edges, 396 diseases.
      - *Tier 2:* withdrawn or black-box-warning drugs that share $>=2$ pharmacological targets.
      - *Tier 3:* phenotype overlap (circular; built, not evaluated).
    - Pairs in both sets (339) are removed.
  ],
  [
    #set text(size: 17pt)
    *Test set*
    - 187 diseases with benefit and Tier 1 harm
    - 2,423 candidate drugs
    - 1,556 matched pairs over 164 diseases

    #v(4pt)
    #text(fill: grey)[Absence of a harm edge does not mean safe, so Harm\@k is a lower bound.]
  ],
)

// ============================== 7. splits + matched pairs ==============================
= Leakage-safe splits and a degree-matched probe

#grid(columns: (1fr, 1fr), column-gutter: 1cm,
  [
    *No look-alike leakage*
    - Link drugs with Tanimoto $>= 0.60$ on Morgan fingerprints @rogers2010 or a parent--child relation.
    - Whole clusters go to train 60% / calibration 20% / test 20%.
    - All drug--disease edges of calibration and test drugs are *stripped* from the training graph.
    - Automated check: no test drug within 0.60 of a train drug.
  ],
  [
    *Matched pairs*
    - Popular drugs rank high anyway, so a model could look "safe" by chance.
    - For each harm drug we pair a *benefit drug of similar popularity* (degree within about 2x, preferring a shared target).
    - Question: does the model score the benefit drug higher?
    - Chance is 0.5.
  ],
)

// ============================== 8. metrics ==============================
= What we measure

#table(columns: (auto, 1fr), stroke: none, inset: (y: 7pt, x: 8pt), align: left,
  [*Hits\@10*], [Do known treatments appear in the top 10? (the usual metric)],
  [*Polarity AUROC*], [Chance that a benefit drug outscores a harm drug. 0.5 = no sign information; below 0.5 = harm ranked higher],
  [*Harm\@10*], [Share of the top 10 that are Tier 1 harm drugs (lower is better)],
  [*Matched-pair accuracy*], [How often the benefit drug beats its popularity-matched harm drug],
  [*Coverage*], [Share of diseases and drugs a model can score at all. Missing drugs are left out, never scored as zero],
)
#v(4pt)
#text(size: 15pt, fill: grey)[All averaged over diseases, with 95% bootstrap intervals over diseases. Harm\@10 is only comparable within one candidate set.]

// ============================== 9. systems ==============================
= Systems we audit

#table(columns: (auto, 1fr, auto), stroke: 0.5pt + luma(180), inset: 9pt, align: left,
  table.header[*Arm*][*System*][*Training*],
  [S1], [Degree prior, network proximity @guney2016, 2-hop path count], [none],
  [S2], [TxGNN pretrained logits @huang2024], [pretrained on PrimeKG],
  [S3], [*RotatE embeddings* @sun2019 in four polarity modes], [*trained by us*],
  [S4--5], [Qwen3-8B @yang2025, zero-shot and with graph context], [prompting only],
)
#v(4pt)
#text(size: 16pt)[The deep-learning core is S3: the same model and graph, changing *one factor at a time*.]

// ============================== 10. DL core ==============================
= Deep-learning core: RotatE embeddings

#grid(columns: (1.1fr, 1fr), column-gutter: 0.9cm,
  [
    - Every node gets a complex vector $bold(e) in CC^200$.
    - Every relation $r$ is a *rotation*: $|r_i| = 1$.
    - A triple $(h, r, t)$ scores how close the rotated head lands to the tail:
    $ f(h, r, t) = -norm(bold(h) circle.small bold(r) - bold(t)) $
    - *Training:* push true triples above corrupted ones (negative sampling), PyKEEN @ali2021, batch 2,048, early stopping.
  ],
  [
    #set text(size: 17pt)
    *Our query*
    #block(inset: 9pt, radius: 5pt, fill: blue.lighten(90%))[
      "Does drug $u$ treat disease $d$?" \
      is the score of $(u, #[`INDICATION`], d)$
    ]
    Rank all test drugs by this score for each disease.

    #v(4pt)
    *No test-drug label ever reaches the model:* their drug--disease edges are stripped.
  ],
)

// ============================== 11. ablation ==============================
= One factor at a time: the polarity ablation

#set text(size: 17.5pt)
#table(columns: (auto, auto, auto, 1fr), stroke: 0.5pt + luma(180), inset: 8pt, align: left,
  table.header[*Mode*][*Drug--gene edges*][*Indication / contra.*][*Negatives*],
  [`blind`], [collapsed], [merged], [uniform],
  [`undirected`], [collapsed], [separate], [uniform],
  [`typed`], [full (agonist, antagonist, ...)], [separate], [uniform],
  [`harm_aware`], [full], [separate], [uniform *+ known contraindications*],
)
#v(6pt)
- `undirected` #sym.arrow.r `typed`: does *edge sign* help?
- `typed` #sym.arrow.r `harm_aware`: does *teaching* the model about harm help?
- In `harm_aware`, half of the corrupted triples are replaced by contraindicated pairs of _training_ drugs: "connected through a contraindication" is a *negative*.

// ============================== 12. results table ==============================
= Results: Tier 1, test split

#{
  set text(size: 15.5pt)
  let order = (
    ("Degree prior", "degree_prior"),
    ("Network proximity", "network_proximity"),
    ("Path count", "pathcount_2hop"),
    ("TxGNN (contaminated)", "txgnn_explorer_full_graph"),
    ("RotatE blind", "kge_blind_s42"),
    ("RotatE undirected", "kge_undirected_s42"),
    ("RotatE typed", "kge_typed_s42"),
    ("RotatE harm-aware", "kge_harm_aware_s42"),
  )
  table(columns: (auto, auto, 1fr, 1fr, 1fr, 1fr), align: (left, right, right, right, right, right),
    stroke: 0.4pt + luma(180), inset: 6pt,
    table.header[*System*][*Cov.*][*Hits\@10* #sym.arrow.t][*Pol. AUROC* #sym.arrow.t][*Harm\@10* #sym.arrow.b][*Matched acc.* #sym.arrow.t],
    ..for (name, key) in order {
      (name, cov(key), cell(key, "hits_at_10"), cell(key, "polarity_auroc"), cell(key, "harm_at_10"), cell(key, "matched_pair_acc"))
    },
  )
}
#text(size: 13pt, fill: grey)[Mean (95% bootstrap interval). Cov. = share of 187 test diseases scored (drug coverage: embeddings 58%, TxGNN 48%); each row uses its own pairs, so see "Same pairs" for a common support; chance is 0.5 for AUROC and matched accuracy. Embeddings: one seed, 20 epochs, loss still falling. TxGNN was pretrained on the graph family used for testing.]

// ============================== 13. scatter ==============================
= Retrieval and safety are different axes

#grid(columns: (1.35fr, 1fr), column-gutter: 0.6cm,
  align(center + horizon)[#image("/results/figures/fig_hits_vs_polarity.png", width: 100%)],
  align(horizon)[
    #set text(size: 17pt)
    - Below the dashed line, the model ranks *harm above benefit*.
    - `harm_aware` has the best polarity among trained models but retrieves almost nothing.
    - Path count retrieves more but is less safe.
    - A leaderboard sorted by Hits\@10 alone would hide this.
  ],
)

= Does graph context help a language model?

#{
  set text(size: 16.5pt)
  let order = (
    ("Zero-shot (no context)", "qwen3_8b_zeroshot"),
    ("KG undirected", "qwen3_8b_undirected"),
    ("KG signed", "qwen3_8b_signed"),
    ("KG shuffled (control)", "qwen3_8b_shuffled"),
    ("Random text (control)", "qwen3_8b_randomtext"),
  )
  table(columns: (auto, 1fr, 1fr), align: (left, right, right), stroke: 0.4pt + luma(180), inset: 7pt,
    table.header[*Qwen3-8B regime*][*Polarity AUROC* #sym.arrow.t][*Matched acc.* #sym.arrow.t],
    ..for (name, key) in order { (name, lcell(key, "polarity_auroc"), lcell(key, "matched_pair_acc")) },
  )
}
#v(4pt)
#set text(size: 17pt)
- Zero-shot already separates benefit from harm well above chance.
- *Signed* context scores highest, but the gain is small against the uncertainty (next slide).
- *Undirected* context did _not_ hurt in our probe (a different setting from the single-disease study @lam2026).
- *Random text* of the same length is clearly worse: extra tokens alone can hurt.

= Same pairs, every system

#grid(columns: (1.35fr, 1fr), column-gutter: 0.7cm,
  {
    set text(size: 12.5pt)
    let lab = (
      qwen3_8b_signed: "Qwen3-8B, KG signed", qwen3_8b_undirected: "Qwen3-8B, KG undirected", qwen3_8b_zeroshot: "Qwen3-8B, zero-shot",
      qwen3_8b_shuffled: "Qwen3-8B, KG shuffled", qwen3_8b_randomtext: "Qwen3-8B, random text",
      txgnn_explorer_full_graph: "TxGNN (contaminated)", pathcount_2hop: "Path count", kge_harm_aware_s42: "RotatE harm-aware",
      degree_prior: "Degree prior", kge_undirected_s42: "RotatE undirected", network_proximity: "Network proximity",
      kge_blind_s42: "RotatE blind", kge_typed_s42: "RotatE typed",
    )
    table(columns: (auto, 1fr, 1fr), align: (left, right, right), stroke: 0.4pt + luma(180), inset: 3.5pt,
      table.header[*System*][*Matched acc.*][*vs zero-shot*],
      ..for r in cs {
        (lab.at(r.at(0)),
         [#f3(float(r.at(3))) #text(size: 10pt, fill: luma(110))[(#f3(float(r.at(4)))--#f3(float(r.at(5))))]],
         if r.at(7) == "" { [reference] } else { [#sf(float(r.at(7)))] })
      },
    )
  },
  [
    #set text(size: 16.5pt)
    *Fair comparison:* the *same* #cs.at(0).at(1) pairs (#cs.at(0).at(2) diseases) for every system: the subset of the 1,556 matched pairs that all systems can score.
    - Language models and TxGNN form the top group.
    - Trained embeddings and heuristics sit well below.
    - Signed vs zero-shot: about +0.05, but the paired 95% interval (#sf(float(cs.at(0).at(8))) to #sf(float(cs.at(0).at(9)))) includes 0: *not shown to help*.
    - Random text is significantly worse.
    #text(size: 13pt, fill: grey)[Caveat: a zero-shot LLM may already know many contraindications.]
  ],
)

/* ---------------------------------------------------------------------------------------------
   OUT OF SCOPE FOR THIS VERSION: conformal safety filter. Not run.

= A post-hoc safety filter
Harm@10 vs Hits@10 retained at alpha in {0.20, 0.10, 0.05}.
--------------------------------------------------------------------------------------------- */

// ============================== 14. findings ==============================
= What we found

#set text(size: 18.5pt)
+ *Polarity blindness appears in our trained embeddings (single seed).* `blind`, `undirected`, `typed` all sit below 0.5 AUROC (#val("kge_blind_s42", "polarity_auroc"), #val("kge_undirected_s42", "polarity_auroc"), #val("kge_typed_s42", "polarity_auroc")) and near chance on matched pairs. Edge direction alone did not help.
+ *Teaching harm raises polarity but breaks retrieval.* `harm_aware`: AUROC #val("kge_harm_aware_s42", "polarity_auroc"), but Hits\@10 #val("kge_harm_aware_s42", "hits_at_10"). It learned to avoid anything that looks risky, including real treatments.
+ *Simple signals are competitive.* Path count matches `harm_aware` on matched accuracy (#val("pathcount_2hop", "matched_pair_acc")) while keeping Hits\@10 near 0.1.
+ *Language models and TxGNN lead on identical pairs;* graph context adds little for the LLM, random text hurts it.
+ *Robust to label-restating paths.* Removing every pair that keeps a drug--phenotype--disease path changes no metric by more than about 0.02.

// ============================== design decisions ==============================
= Design decisions and their costs

#set text(size: 12.5pt)
#table(columns: (1.3fr, 1.5fr, 1.5fr), stroke: 0.5pt + luma(180), inset: 3.5pt, align: left,
  table.header[*Decision*][*Why*][*Cost accepted*],
  [Headline harm = explicit `CONTRAINDICATION` edge], [a database flag, not derived from features a model sees], [incomplete labels: Harm\@k is a lower bound],
  [Split by similarity cluster], [no test drug within Tanimoto 0.60 of a training drug], [fewer analogues to learn from],
  [Strip test and calibration drug--disease edges], [no label can leak into a model or prompt], [test drugs are cold-start],
  [Drop drug--drug edges for embeddings], [they may encode indication-like relations], [only 58% of drugs can be scored],
  [Degree-matched benefit/harm pairs], [removes the popularity shortcut], [unmatched harm drugs left out],
  [Harm-aware negatives for half of each batch], [direct supervision against harm], [retrieval collapses; not tuned],
  [Qwen3-8B 4-bit on a 6 GB GPU, matched pairs only], [five regimes in about 3.5 h], [no Hits\@10 for the LLM; one small model],
  [Compare on the same pairs], [fair across different drug sets], [1,132 pairs, 120 diseases remain],
  [One seed, 20 epochs], [fits the time budget], [no training-variance interval],
)
#v(4pt)
#text(size: 13pt, fill: grey)[Two tensions drive the results: *safety vs coverage* (leakage controls shrink what embeddings can score) and *supervision vs retrieval* (the only mode that learns polarity also pushes away real treatments).]

// ============================== 15. limitations / next ==============================
= Honest limits and what is next

#grid(columns: (1fr, 1fr), column-gutter: 1cm,
  [
    *Limits*
    - Single seed, 20 epochs; loss still falling.
    - Embeddings score 58% of drugs, TxGNN 48%.
    - TxGNN is contaminated by PrimeKG pretraining.
    - Harm labels are incomplete and *not clinically validated* (database flags only).
    - Hard-negative fraction not tuned.
  ],
  [
    *Next*
    - Future work: tune the harm-aware trade-off (fewer hard negatives, longer training, more seeds).
    - Language-model arm: more models and prompts; separate what the LLM already knows from what the graph adds.
    - A post-hoc *conformal safety filter* @angelopoulos2024 with a guarantee on Harm\@10.
    - Clinician review of harm sets.
  ],
)

// ============================== 16. takeaways ==============================
= Takeaways

#set text(size: 21pt)
- *Close in the graph is not therapeutic.* Models that read connection as promise can rank harmful drugs above helpful ones.
- *Hits\@10 hides it.* Report polarity next to recall, with popularity-matched controls.
- *Sign information alone was not enough;* explicit harm supervision helps polarity, at a cost we now know how to measure.
- *All numbers come from a frozen, leakage-safe benchmark* with confidence intervals and stated coverage.

#v(6pt)
#text(size: 16pt, fill: grey)[Code: #link("https://github.com/dmunish/deep-learning")[github.com/dmunish/deep-learning]]

// ============================== 17. refs ==============================
= References

#bibliography("refs.bib", style: "ieee", title: none)
