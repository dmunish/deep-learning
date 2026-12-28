// The talk, plain version: default Typst, with only the story, the copy and the drawings doing the work.
// Every number is read from paper/numbers.json (python -m polarity.paper_numbers); none is typed here, and
// `python -m polarity.paper_numbers --lint paper/slides.typ` fails if one is. Drawings and charts are in slides_lib.typ.
// Build: make slides. A designed version (task P6) will follow; this file is its storyboard.
//
// Writing rules for the slides:
//  1. One idea per slide. The title is the claim, written as a sentence, not a topic.
//  2. Example before term: show timolol, then name the idea. Define a word once, where it is first needed, and keep using that word.
//  3. Each slide uses only what earlier slides introduced.
//  4. Short sentences, plain words, no jargon without a definition. Few numbers, always with what they mean (a coin flip is the dashed line).
//  5. Say which test setting and which score a chart shows, and use one axis for charts that are meant to be compared.
//  6. Show the honest result, including the failures and the limits.
//  7. Nothing below 18pt. No section dividers, no agenda, no recap slides: the story carries itself.
//  8. The page is about 29.7 by 16.7 cm: if a slide overflows, cut words, do not shrink the type.
#set document(title: "Cure or Cause? A Reality Check on Polarity Blindness in Drug-Repurposing Models", author: ("Danish Munib", "Abdur Rehman Shafique", "Mohammad Taimoor Asad"))
#import "slides_lib.typ": *
#import "lib.typ": num, numsd, numci, numto

#set page(paper: "presentation-16-9", margin: (x: 1.8cm, top: 1.4cm, bottom: 1.6cm), footer: align(right, text(size: 18pt, fill: gray)[#context counter(page).display()]))
#set text(size: 24pt)
#set par(leading: 0.6em, spacing: 0.9em)
#set list(spacing: 0.8em)
#set enum(spacing: 0.8em)
#set table(inset: 7pt, stroke: (x, y) => if y == 0 { (bottom: 1pt) } else { (bottom: 0.5pt + luma(200)) })
#show table: set text(size: 20pt)
#show heading.where(level: 1): it => { pagebreak(weak: true); set text(size: 32pt); it; v(0.1cm) }
#let cap(body) = text(size: 22pt, fill: luma(40))[#body]
#let cap-small(body) = text(size: 20pt, fill: luma(40))[#body]

// the six trained models: label, family, variant (the key is family.setting.variant.score)
#let models6 = (
  ("Embedding, plain negatives", "kge", "uniform_joint"),
  ("Embedding, harmful negatives", "kge", "contra_a050"),
  ("Embedding, new loss", "kge", "proposed"),
  ("Two-tower, indications", "tt", "ind_only"),
  ("Two-tower, harmful negatives", "tt", "joint_contra"),
  ("Two-tower, separate heads", "tt", "decoupled"))
// the six as bar rows, one key per score in cols
#let model-rows(setting, cols) = models6.map(((l, f, v)) => (label: l, group: "model", keys: cols.map(c => f + "." + setting + "." + v + "." + c)))
// the six as bar rows for the per-label-kind keys "tier.cold.kind.scorer", plus the rule that prefers drugs with fewer known targets
#let tier-scorers = ("uniform_joint", "contra_a050", "proposed", "tt_ind_only", "tt_joint_contra", "tt_decoupled")
#let tier-rows(kinds) = {
  let rows = models6.zip(tier-scorers).map(((m, sc)) => (label: m.at(0), group: "model", keys: kinds.map(k => "tier.cold." + k + "." + sc)))
  rows.push((label: "Rule: fewer known targets", group: "rule", keys: kinds.map(k => "tier.cold." + k + ".rule_few_targets")))
  rows
}

#align(horizon)[
  #text(size: 72pt, weight: "bold")[Cure or Cause?]

  #text(size: 28pt, weight: "bold")[A Reality Check on Polarity Blindness \ in Drug-Repurposing Models]

  #v(0.6cm)
  #text(size: 22pt)[Danish~Munib~(461050) · Abdur~Rehman~Shafique~(453956) · Mohammad~Taimoor~Asad~(458118)] // lint-ok
]

= One medicine, two diseases
#hook-diagram()
Timolol is an eye medicine. In our data it is approved for open-angle glaucoma, a disease with too much pressure inside the eye. The same data also lists it as a documented "do not use" for emphysema, a lung disease.

*Same drug, opposite meaning.* A computer that suggests medicines has to know which is which.

= Repurposing means finding missing lines
#grid(columns: (15cm, 1fr), column-gutter: 1cm, align: horizon,
  kg-graph(missing: true),
  text(size: 20pt)[
    *Repurposing* finds a new job for an old drug. The facts form a *map* of drugs, genes (which build the proteins drugs act on) and diseases: #num("bench.n_drugs") drugs and #num("bench.n_disease_nodes") diseases.

    Three kinds of line (simplified): *targets*, *linked to* and *treats*.

    We hide some "treats" lines and ask which drugs probably treat each disease. A good model ranks the real treatments first.
  ])

= One receptor, opposite verdicts
#real-snippet()
#cap[A real piece of the OptimusKG graph. Timolol blocks two receptors, shown here by their genes. Glaucoma is linked to both, emphysema to the second, so the map shows the same neighbourhood for a disease the drug helps and one it harms. We call the missing skill *polarity*: does a link point towards benefit, or towards harm?]

= Nothing in the map says which way to push
#cap[*Lines from a drug carry a direction.* "Antagonist" or "inhibitor" says the drug turns a gene down.

*Lines from a disease do not.* "Linked to" says a gene is involved, not whether the disease needs more of it or less. Timolol turns down the second receptor; the map cannot say whether that helps or hurts.

*The verdicts are not on the map.* Plain training sees only the "treats" lines. Harm labels reach a model only if we hand them over as wrong answers.

So a cleverer architecture cannot find the answer by looking harder: the direction is not in its input. We tested embedding and two-tower models, not graph neural networks, so for those this is an argument, not a result.]

= Our question
#v(0.4cm)
If a model misses a good drug, we lose a chance. If it suggests a harmful drug, a patient could be hurt.

Yet the usual score only asks whether good drugs rank high. It never checks what happens to the harmful ones.

#v(0.4cm)
#text(size: 30pt, weight: "bold")[Can today's models tell a drug that helps a disease from one that harms it?]

= What counts as helps, and what as harms
#table(columns: (10cm, 1fr, 3cm), align: left + horizon,
  [*Label*], [*In plain words*], [*Pairs*],
  [#helps[Helps]: approved use], [Doctors use it for this disease.], [#num("bench.tier.indication")],
  [#harms[Harms]: contraindication], [Do not use it for this disease.], [#num("bench.tier.contraindication_abs")],
  [#harms[Harms]: relative contraindication], [Use with great care.], [#num("bench.tier.contraindication_rel")],
  [#harms[Harms]: withdrawn], [Pulled from the market.], [#num("bench.tier.withdrawn")],
  [#harms[Harms]: boxed warning], [The strictest warning on the label.], [#num("bench.tier.warning_boxed")])
#cap[The first three are about one drug and one disease. Withdrawn and boxed warnings belong to the drug as a whole, so they are weaker labels. All labels are imperfect, and we measure how much later. Sources: OptimusKG, SIDEKICK, ChEMBL and Open Targets.]

= The test: which of two drugs helps?
#pair-demo()
#cap[For one disease we score a helpful and a harmful drug. Did the helpful one score higher? That is one test item, and we built #num("bench.n_matched_pairs") of them. Every score here reads on one scale, and the dashed line in every chart is the coin flip:]
#v(0.1cm)
#scale-strip()

= Popularity is a shortcut
#uses-demo()
#v(0.2cm)
#cap[In our data, helpful drugs usually have many known uses and harmful drugs few. So a rule that never looks at the disease, "pick the drug with more known uses", already scores #num("prior.warm.ind_count.polarity") on drugs the model has seen. We call it a *disease-blind rule* and use it as a yardstick: *a model that cannot beat it has learned nothing about the disease.*]

= So we match the pairs
#v(0.3cm)
Every test pair is *matched*: the helpful and the harmful drug are equally well connected in the graph and have a similar number of known targets (the proteins a drug acts on). A popularity shortcut has nothing to grab.

We also report a *matched score*, which compares only equally popular drugs, so that a model has to read the disease to do well.

Why bother? The findings that follow only mean something if a model cannot win on popularity alone.

= Seen drugs and new drugs
#grid(columns: (1fr, 1fr), column-gutter: 1cm, align: top,
  align(center)[*Seen drug* \ #shelf()],
  align(center)[*New drug* \ #shelf(new: true)])
#cap[A *seen* drug is one the model met in training: it knows some of its other uses. A *new* drug is hidden completely, the real repurposing situation and the hard one. We hide whole families of look-alike drugs, so near-copies cannot give the answer away. Our main test hides groups of chemically similar drugs (#num("bench.split.cold_drug_tanimoto.pairs") pairs); three other ways of hiding drugs check that nothing depends on that choice.]

= Four kinds of model
- *Embedding models* turn every drug and disease into a point on a map.
- *Two-tower models* use one small neural network to read a drug and another to read a disease, then compare.
- *Language models* are chatbots that we simply ask in plain English: Qwen3 8B and Gemma 4 (general) and MedGemma 2 (medical training).
- *Disease-blind rules* are simple counters that never look at the disease. They are the yardstick.
#v(0.3cm)
In the charts, #text(fill: c-model, weight: "bold")[blue] marks trained models, #text(fill: c-llm, weight: "bold")[purple] language models and #text(fill: c-rule, weight: "bold")[orange] rules. One more score, based on gene networks and needing no training, appears where we reach it.

= Embedding models: points on a map
#grid(columns: (15cm, 1fr), column-gutter: 1cm, align: horizon,
  embedding-map(),
  text(size: 22pt)[
    Each drug and each disease becomes a list of #num("grid.dim") numbers: a *point* on a map.

    Training *pulls* true facts together and *pushes* made-up false ones apart. The false ones are *negative examples*.

    We use RotatE and ComplEx. A limit: the drug must already be on the map.
  ])

= Teaching a model what is wrong
A model learns from right answers (known helpful pairs) and from wrong answers, the negative examples. Which wrong answers we show matters: good wrong answers teach more than random ones. We tried three ways:
+ *Plain negatives.* Any pair we know nothing about counts as wrong.
+ *Harmful negatives.* Half of the wrong answers are known harmful pairs, so the model is told directly.
+ *Our new loss.* It scores helpful and harmful pairs separately, and brings harmful examples in gradually.
#v(0.3cm)
#cap[We ran #num("grid.total_runs") embedding runs, mixing these choices with different amounts of harmful negatives.]

= Two-tower models read the drug's features
#two-tower()
#cap[One small network reads a drug's structure and known targets, another reads a disease's genes, and we compare the two points. Because it reads the drug's features, it can score drugs it has never seen. Variants: indications only; harmful pairs as wrong answers too; separate "helps" and "harms" heads.]

= Seen drugs: high scores, but they are popularity
#cap[*Overall score:* how often a helpful drug outscores a harmful one for the same disease. Every trained model reaches at least #num("warm.models_min"), but the rule that only counts known uses reaches #num("prior.warm.ind_count.polarity"). The *matched score* compares only equally popular drugs: the rule drops to a coin flip, and so do the embedding models. Two-tower models keep some signal.]
#v(0.1cm)
#panels(
  model-rows("warm", ("polarity", "matched_n_ind")) + ((label: "Rule: counts known uses", group: "rule", keys: ("prior.warm.ind_count.polarity", "prior.warm.ind_count.matched_n_ind")),),
  ([Overall score], [Matched score]), bar-w: 5.6cm, label-w: 9.6cm, pad: 1.5cm, height: 0.64cm, size: 18pt, head: 0.9cm) // lint-ok

= Harmful negatives lift the same-drug score
#cap[The *same-drug score* takes a drug like timolol that helps one disease and harms another: does the model rank it higher where it helps? A score that depends only on the drug is a coin flip. Harmful negatives lift it on seen drugs from #num("kge.warm.uniform_joint.within_drug") to #num("kge.warm.contra_a050.within_drug") and on new drugs from #num("kge.cold.uniform_joint.within_drug") to #num("kge.cold.contra_a050.within_drug"). The overall score on new drugs hardly moves.]
#v(0.1cm)
#bars("within", height: 0.7cm)

= Our new loss failed its own test
#cap[Before running our new loss, we wrote down a pass-or-fail rule: the same-drug score or the harm check must improve, ranking quality must be kept, and the gain must show in two of three random starts. Against the best simple harmful-negative baseline:]
#v(0.1cm)
#table(columns: (1fr, 5cm, 3cm), align: left + horizon,
  [*Check*], [*Change*], [*Verdict*],
  [Same-drug score up by #num("gate.margin") or more, matched score not lower?], [#num("gate.diff.within_drug"), #num("gate.diff.matched_degree")], [#chk("gate.check.polarity_gain")],
  [Or harmful drugs in the top ten down by #num("gate.margin") or more?], [#num("gate.diff.harm10")], [#chk("gate.check.harm_gain")],
  [Top-ten hits kept to within #num("gate.hits_tol")?], [#num("gate.diff.hits10")], [#chk("gate.check.hits_preserved")],
  [The gain shows in two of three random starts?], [], [#chk("gate.check.seed_consistent")])
#v(0.1cm)
#cap[Ranking quality fell far beyond what we allowed, so the verdict is a *negative result*. Harmful negatives give the same gain at no such cost.]

= New drugs: models lead only on contraindications
#cap-small[*Pair accuracy* on new drugs, by kind of harm label. Only #num("tier.cold.abs.share") of pairs carry a documented contraindication, the strongest label, and there the embedding models beat the rule. On withdrawn drugs, a flag on the drug and not the disease, the rule wins: harmful drugs almost always have a known target (#num("x11.harm_no_targets") have none, against #num("x11.benefit_no_targets") of helpful ones).]
#v(0.1cm)
#panels(tier-rows(("all", "abs", "withdrawn")),
  ([All pairs], [Contraindication], [Withdrawn drug]),
  lo: 0.4, hi: 0.9, ticks: (0.4, 0.6, 0.8), label-w: 9cm, bar-w: 3.9cm, pad: 1.5cm, height: 0.62cm, size: 18pt, head: 0.9cm) // lint-ok

= The best trained model reads drugs, not diseases
#cap[One trained model stands out on new drugs: the two-tower model with separate heads. Is it reading the disease? We split its score into a *drug part* (the drug's average score over all diseases) and a *disease part* (what is left).]
#bars("lead", height: 0.8cm)
#cap[The drug part alone keeps the whole score and the disease part is a coin flip. Its same-drug score is only #num("tt.cold.decoupled.within_drug"). That also explains its #num("tier.cold.withdrawn.tt_decoupled") on withdrawn drugs: it learned which drugs are flagged. The same holds on all four new-drug settings.]

= Language models need the drug's name
#cap-small[We ask #emph[“Does timolol treat open-angle glaucoma? Answer Yes or No.”] With *names hidden* the drug's name becomes a code; its mechanism and target genes stay. Pair accuracy on #num("cmp.slice_pairs") new-drug test pairs: with names, the language models are close to the best trained model; without, they fall below a rule that only counts targets.]
#v(0.1cm)
#kbars((
  ("Qwen3 8B, names visible", "llm.qwen3_8b.zeroshot", "llm"),
  ("MedGemma 2, names visible", "llm.medgemma2_e4b.zeroshot", "llm"),
  ("Gemma 4, names visible", "llm.gemma4_e4b.zeroshot", "llm"),
  ("Qwen3 8B, names hidden", "llm.qwen3_8b.name_masked", "llm"),
  ("MedGemma 2, names hidden", "llm.medgemma2_e4b.name_masked", "llm"),
  ("Gemma 4, names hidden", "llm.gemma4_e4b.name_masked", "llm"),
  ("Two-tower, separate heads", "cmp.model.tt_decoupled.slice", "model"),
  ("Rule: fewer known targets", "cmp.prior.few_targets.slice", "rule"),
), hi: 0.9, height: 0.6cm, size: 18pt) // lint-ok

= A mechanism score also leaks drug evidence
#cap-small[A score that needs no training: how close are a drug's targets to the disease's genes in the gene-interaction network? But those disease-gene links come from Open Targets, which counts evidence from drugs already used for the disease, so a helpful drug can look close because it put the gene there. Pair accuracy on new drugs:]
#v(0.1cm)
#kbars((
  ("As built", "leak.drug.orig.pair_acc", "model"),
  ("Random genes removed", "leak.drug.control.pair_acc", "plain"),
  ("Drug evidence removed", "leak.drug.removed.pair_acc", "model"),
  ("Helpful drugs' targets removed", "leak.helpful.removed.pair_acc", "model"),
), hi: 0.8, height: 0.66cm) // lint-ok
#cap-small[Removing as many random genes changes little; removing drug evidence takes away most of the edge. So it is not mechanism evidence.]

= Can a model see future harm coming?
Some drugs are flagged only later. We use two releases of the Open Targets drug warnings:
+ Train on the *older* release.
+ In the *newer* release, #num("temporal.n_pairs") drug-disease pairs became harmful, from #num("temporal.n_drugs_with_pairs") drugs newly withdrawn or given a boxed warning.
+ For each, pick five look-alike *controls*: same disease, equally connected, never flagged.
+ The *future-harm score* is how often the model ranks a control above the soon-to-be-harmful pair. One half means the model is blind.

= No model sees future harm coming
#cap[Future-harm score. Below the dashed line, the soon-to-be-harmful pair looks _more_ plausible than its controls: the embedding models would have recommended it. Only #num("temporal.n_drugs_with_pairs") drugs carry these pairs, so the uncertainty is large.]
#v(0.1cm)
#bars("temporal", height: 0.68cm)

= Every high score had a shortcut behind it
#[
#show table: set text(size: 18pt)
#table(columns: (5.4cm, 1fr, 1fr), align: left + horizon, inset: 5pt,
  [*Shortcut*], [*How we exposed it*], [*What we found*],
  [The drug's popularity], [Matched score on seen drugs], [A rule beats every model; embeddings fall to a coin flip],
  [Drug-level flags], [Scores split by kind of harm label], [Models lead the rule only on documented contraindications],
  [The drug's identity], [Drug part and disease part of a score], [The best trained model's disease part is a coin flip],
  [The drug's name], [Names replaced by codes], [Language models fall to #numto("llm.masked_min", "llm.masked_max")],
  [Drug evidence in gene links], [Recomputed without it], [The mechanism score loses most of its edge],
  [Looking backwards], [Harms flagged after training], [No model sees them coming],
  [Our new loss], [A pass-or-fail rule set in advance], [Failed; harmful negatives do as well])
]

= A checklist for evaluators
+ *Report a disease-blind rule*, such as counting a drug's known uses. On seen drugs it beat every model we trained.
+ *Do not trust the overall score.* Report the matched score and the same-drug score, and say how many drugs the second covers.
+ *Report results by kind of harm label.* Documented contraindications and drug-level flags behave differently, and an average hides it.
+ *Test on new drugs*, and on harms flagged after the training data were frozen.

= What we did not show, and where next
#text(size: 20pt)[
- The labels are imperfect. Against current FDA labels, a strict rule confirmed #numci("labels.fda.harm.strict") of our harm pairs, against #numci("labels.fda.control.strict") of random control pairs. It is a blunt rule, so these are lower bounds.
- Withdrawn and boxed-warning flags belong to the drug, not to one disease.
- The future-harm test rests on #num("temporal.n_drugs_with_pairs") drugs. The label-kind and leak checks cover one new-drug setting.
- We did not test whether the language models saw our labels in training, and we did not show that models can _never_ learn polarity.

*Where next.* Models need evidence that is specific to the disease, for example how a drug changes gene activity in cells compared with how the disease changes it. Matched pairs, a same-drug check and a disease-blind rule are cheap to add to any such work.
]

= The five test settings
#jtable("splits", size: 20pt)

= All models on new drugs
#jtable("full_cold", size: 18pt)

= Accuracy by kind of harm label
#jtable("tiers_cold", size: 18pt)

= Language models in full
#jtable("llm", size: 20pt)
