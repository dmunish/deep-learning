// The course talk, plain version: default Typst, with only the story, the copy and the drawings doing the work.
// Every number is read from paper/numbers.json (python -m polarity.paper_numbers); none is typed here, and
// `python -m polarity.paper_numbers --lint paper/slides.typ` fails if one is. Drawings and charts are in slides_lib.typ.
// Build: make slides. A designed version (task P6) will follow; this file is its storyboard.
//
// Writing rules for the slides:
//  1. One idea per slide. The title is the claim, written as a sentence or a question, not a topic.
//  2. Example before term: show timolol, then name the idea. Define a word once, where it is first needed, and keep using that word.
//  3. Each slide uses only what earlier slides introduced: the problem, the playground, the contenders, the findings.
//  4. Short sentences, plain words, no jargon without a definition. Few numbers, always with what they mean (a coin flip is the dashed line).
//  5. Show the honest result, including the failures and the limits.
//  6. Nothing below 18pt.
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

#align(horizon)[
  #text(size: 22pt, fill: gray)[Deep Learning course project]

  #text(size: 72pt, weight: "bold")[Helps or Harms?]

  #text(size: 32pt)[Can a computer tell a medicine that helps a disease from one that harms it?]
]

= The talk in five parts
Five stops, and no biology or machine-learning background needed. We build every idea we need, one step at a time, before we use it.
+ *The problem.* What are we asking, and why can a computer get it dangerously wrong?
+ *The playground.* The data, and a fair test.
+ *The contenders.* The models we put to the test.
+ *What we found.* Including the things that did not work.
+ *Take-aways.* What to remember, and what to check next time.

= Part 1: The problem
#v(2cm)
#text(size: 30pt)[What is drug repurposing, and what could go wrong when a computer does it?]

= One medicine, two diseases
#hook-diagram()
Timolol is an eye medicine. In our data it is approved for open-angle glaucoma, a disease with too much pressure inside the eye. The same data also lists it as a documented "do not use" for emphysema, a lung disease.

*Same drug, opposite meaning.* A computer that suggests medicines has to know which is which.

= Repurposing: a new job for an old drug
Inventing a new drug takes many years and a great deal of money. Drug repurposing takes a shortcut: look among the medicines that already exist and ask which one might also help a disease it was never made for.

Think of a key cut for one lock: repurposing checks whether it also opens another.

There are #num("bench.n_drugs") medicines and #num("bench.n_disease_nodes") diseases and related conditions in our data, far too many pairs to test by hand. A computer can *rank* the options, so that researchers try the most promising ones first.

= Medicine as a map of facts
A *knowledge graph* is a map of facts, a bit like a subway map. Each dot is a thing, and each line is something known about two things.

Ours has three kinds of dots: *drugs*, *genes* (the instructions cells use to build proteins, which are what most drugs act on) and *diseases*. It is a public resource called OptimusKG, and it has #num("bench.n_drugs") drugs and #num("bench.n_disease_nodes") diseases and related conditions.

Why a map? The facts about medicine are scattered over countless papers and databases. Put on one map, they let a computer look at the whole picture at once, and notice links that no single paper states.

= Lines are facts
#grid(columns: (15cm, 1fr), column-gutter: 1cm, align: horizon,
  kg-graph(),
  text(size: 22pt)[
    Three kinds of line:

    *Targets.* A drug acts on the protein a gene makes.

    *Linked to.* A gene plays a role in a disease.

    *Treats.* Doctors approve the drug for the disease.

    Everything else in this talk is built on this one picture.
  ])

= The game: find the missing line
#grid(columns: (15cm, 1fr), column-gutter: 1cm, align: horizon,
  kg-graph(missing: true),
  text(size: 22pt)[
    To train a model, we hide some of the "treats" lines and show it the rest of the map.

    Then we ask: for each disease, which drugs probably treat it? The model returns a ranked list.

    A good model puts the real treatments near the top. The usual score is simply: is a real treatment in the top ten?
  ])

= The catch: look-alike neighbours
#neighbourhood()
A drug that harms a disease often acts on the same biology as one that helps it. So on the map the two drugs sit in the same neighbourhood, linked to the same genes, and look equally promising.

A model that learns "close means good" cannot tell them apart.

= One helps. One harms. Same neighbours.
#neighbourhood(signs: true)
Here is the truth: drug A helps this disease and drug B harms it, and the map alone cannot tell. We call the missing skill *polarity*: does a link point towards benefit, or towards harm? A model that cannot tell is *polarity-blind*.

= Our question
Why does this matter? If a model misses a good drug, we lose a chance. If it suggests a harmful drug, a patient could be hurt.

Yet the usual score only asks whether good drugs rank high. It never checks what happens to the harmful ones.

#v(0.4cm)
#text(size: 30pt, weight: "bold")[Can today's models tell a drug that helps a disease from one that harms it?]

= Part 2: The playground
#v(2cm)
#text(size: 30pt)[Before any model: what data do we have, what counts as "helps" and "harms", and how do we test fairly?]

= Where the facts come from
Four public sources feed our experiments.
#table(columns: (4cm, 1fr, 1fr), align: left + horizon,
  [], [*What it gives us*], [*Why it matters*],
  [OptimusKG], [The map, plus its own "do not use" labels.], [The world the models learn from.],
  [SIDEKICK], [More "do not use" labels, read from FDA drug labels.], [A second, independent source of harm labels.],
  [ChEMBL], [Drugs withdrawn from the market.], [Harm that belongs to a drug, not to one disease.],
  [Open Targets], [Gene-disease strength; drug warnings at two dates.], [Gene links, and the future-harm test.])

= What counts as helps, and what as harms
#table(columns: (10cm, 1fr, 3cm), align: left + horizon,
  [*Label*], [*In plain words*], [*Pairs*],
  [#helps[Helps]: approved use], [Doctors use it for this disease.], [#num("bench.tier.indication")],
  [#harms[Harms]: contraindication], [Do not use it for this disease.], [#num("bench.tier.contraindication_abs")],
  [#harms[Harms]: relative contraindication], [Use with great care.], [#num("bench.tier.contraindication_rel")],
  [#harms[Harms]: withdrawn], [Pulled from the market.], [#num("bench.tier.withdrawn")],
  [#harms[Harms]: boxed warning], [The strictest warning on the label.], [#num("bench.tier.warning_boxed")])
#cap[The first three are about one drug and one disease. Withdrawn and boxed warnings are about the drug as a whole; we attach them to diseases through shared targets, so they are weaker labels. All labels are imperfect, and we measure how much later.]

= The test: which of two drugs helps?
#pair-demo()
For one disease we pick a drug that helps and a drug that harms, and ask the model to score both. Did the helpful drug get the higher score? That is one test item, and we built #num("bench.n_matched_pairs") of them.

A model that guesses scores one half, so every score here reads on one scale: *one half is a coin flip, one is perfect*.

= A shortcut to beware: popularity
#uses-demo()
#v(0.3cm)
In our data, helpful drugs usually have many known uses and harmful drugs few. So a rule that never looks at the disease, "pick the drug with more known uses", already does well: on drugs the model has seen, it scores #num("prior.warm.ind_count.polarity").

We call this a *disease-blind rule*. It is our yardstick: *a model that cannot beat it has not learned anything about the disease.*

= So we match the pairs
In every test pair, the helpful and the harmful drug are *matched*: equally well connected in the graph, and with a similar number of known targets (the proteins a drug acts on). A popularity shortcut now has nothing to grab.

We also compute scores that compare only equally popular drugs, so that a model has to read the disease to do well.

Why bother? Because the findings that follow only mean something if a model cannot win on popularity alone.

= Four scores, one scale
- *Overall score.* For each disease, how often does a helpful drug score above a harmful one? Averaged over diseases.
- *Pair accuracy.* The same, on the matched pairs only.
- *Matched score.* Compare only drugs with a similar number of known uses, so popularity cannot help.
- *Same-drug score.* Take a drug like timolol that helps one disease and harms another. Does the model rank it higher where it helps? A score that depends only on the drug is a coin flip.
#v(0.3cm)
#scale-strip()

= Seen drugs and new drugs
#grid(columns: (1fr, 1fr), column-gutter: 1cm, align: top,
  align(center)[*Seen drug* \ #shelf()],
  align(center)[*New drug* \ #shelf(new: true)])
A *seen* drug is one the model met in training: it knows some of its other uses. A *new* drug is hidden completely, which is the real repurposing situation, and the hard one. To keep it fair we hide whole families of look-alike drugs, so near-copies cannot give the answer away.

= Five ways to hide drugs
Five test settings. Four hide drugs in different ways: look-alike groups is our *main test*, and the others check that our findings do not depend on that one choice.
#table(columns: (7cm, 1fr, 3cm), align: left + horizon,
  [*Setting*], [*What the model has never seen*], [*Test pairs*],
  [Seen drugs], [Nothing: it saw the drug's other uses], [#num("bench.split.warm.pairs")],
  [New: look-alike groups], [Chemically similar drugs, hidden together], [#num("bench.split.cold_drug_tanimoto.pairs")],
  [New: structure map], [Clusters on a map of drug structure], [#num("bench.split.cold_drug_umap.pairs")],
  [New: drug class], [Drugs with the same targets or class], [#num("bench.split.cold_drug_target_atc.pairs")],
  [New drug and disease], [Both the drug and the disease], [#num("bench.split.double_cold.pairs")])

= Part 3: The contenders
#v(2cm)
#text(size: 30pt)[Four kinds of competitor, from a simple counter to a chatbot.]

= Four kinds of competitor
- *Embedding models* turn every drug and disease into a point on a map.
- *Two-tower models* use one small neural network to read a drug and another to read a disease, then compare.
- *Language models* are chatbots that we simply ask, in plain English.
- *Disease-blind rules* are simple counters that never look at the disease. They are our yardstick.
#v(0.3cm)
In the charts, #text(fill: c-model, weight: "bold")[blue] marks trained models, #text(fill: c-llm, weight: "bold")[purple] language models and #text(fill: c-rule, weight: "bold")[orange] rules.

= Embedding models: points on a map
#grid(columns: (15cm, 1fr), column-gutter: 1cm, align: horizon,
  embedding-map(),
  text(size: 22pt)[
    Each drug and each disease becomes a list of #num("grid.dim") numbers: a *point* on a map.

    Training *pulls* true facts together and *pushes* made-up false ones apart. The false ones are *negative examples*.

    We use RotatE and ComplEx. A limit: the drug must already be on the map.
  ])

= Teaching a model what is wrong
A model learns from right answers (known helpful pairs) and from wrong answers, the *negative examples*. Which wrong answers we show matters, a bit like studying with an answer key: good wrong answers teach more than random ones. We tried three ways:
+ *Plain negatives.* Any pair we know nothing about counts as wrong.
+ *Harmful-drug negatives.* Half of the wrong answers are known harmful pairs, so the model is told directly.
+ *Our new loss.* It scores helpful and harmful pairs separately, and brings harmful examples in gradually.
#v(0.3cm)
#cap[We ran #num("grid.total_runs") embedding runs, mixing these choices with different amounts of harmful negatives.]

= Two-tower models: two small readers
#two-tower()
#cap[One small network reads a drug's structure and known targets, another reads a disease's genes, and we compare the two points. Because it reads the drug's features, it can score drugs it has never seen. Variants: indications only; harmful pairs as wrong answers too; separate “helps” and “harms” heads.]

= Language models: just ask
#text(size: 28pt)[#emph[“Does timolol treat open-angle glaucoma? Answer Yes or No.”]]

We read how likely the model finds “Yes” against “No”; nothing is written. Three models: Qwen3 8B and Gemma 4 (general) and MedGemma 2 (medical training).
- *Names visible:* the question as above.
- *Names hidden:* the drug's name is replaced by a code. Its mechanism and target genes stay, so we can tell whether the model reasons or only recalls.

= The set-up on one page
- *Data.* A map of drugs, genes and diseases, with "helps" and "harms" labels from four public sources.
- *Test.* Matched pairs: pick the helpful drug. Seen drugs, and four ways of hiding new ones.
- *Contenders.* Embedding models, two-tower models, language models, and disease-blind rules as the yardstick.
- *Reading a score.* The dashed line is a coin flip; one is perfect.
#v(0.3cm)
Now the findings.

= Part 4: What we found
#v(2cm)
#text(size: 30pt)[Where the scores hide shortcuts, and what really works.]

= Seen drugs: every model looks excellent
Our first test: drugs the model has already met. For each disease, how often does a helpful drug score above a harmful one? Every trained model scores at least #num("warm.models_min").
#bars("seen", hide-groups: ("rule",), height: 0.8cm)

= ...but a disease-blind rule wins
Now add the rule that only counts a drug's known uses and never looks at the disease: #num("prior.warm.ind_count.polarity"). In our data helpful drugs have many known uses, so counting is enough. The high scores say very little.
#bars("seen", height: 0.8cm)

= Matched: embeddings fall to chance
#bars("seen_fair", height: 0.72cm)
#cap[The matched score compares only drugs with a similar number of known uses. The rule falls to a coin flip, as it must, and the embedding models fall with it: their high score was the same shortcut. The two-tower models keep some signal (#numto("warm.tt_matched_min", "warm.tt_matched_max")), maybe because they also read targets and structure.]

= Harmful pairs help one strict check
We used known harmful pairs as wrong answers. The same-drug score rises: on seen drugs from #num("kge.warm.uniform_joint.within_drug") to #num("kge.warm.contra_a050.within_drug"), on new drugs from #num("kge.cold.uniform_joint.within_drug") to #num("kge.cold.contra_a050.within_drug"). A real gain on that strict check; the overall score on new drugs hardly moves.
#bars("within", height: 0.8cm)

= Our new loss failed its own test
Before running our own loss, we wrote down a pass-or-fail rule. Compared with the best simple harmful-drug baseline:
#table(columns: (1fr, 6cm, 3cm), align: left + horizon,
  [*Check*], [*Result*], [*Verdict*],
  [Same-drug score up by at least #num("gate.margin"), without lowering the matched score?], [#num("gate.diff.within_drug") and #num("gate.diff.matched_degree")], [#chk("gate.check.polarity_gain")],
  [Or fewer harmful drugs in the top ten, by at least #num("gate.margin")?], [#num("gate.diff.harm10")], [#chk("gate.check.harm_gain")],
  [Ranking quality kept (top-ten hits) to within #num("gate.hits_tol")?], [#num("gate.diff.hits10")], [#chk("gate.check.hits_preserved")],
  [The gain shows in at least two of three random starts?], [], [#chk("gate.check.seed_consistent")])
Ranking quality fell far beyond what we allowed, so the verdict is a *negative result*. Simple harmful-drug negatives give the same gain at no such cost.

= New drugs: no clear win over a rule
#bars("new_pairs", drop: ("llm",), height: 0.74cm)
#cap[A rule that just prefers drugs with fewer known targets does about as well as the trained models. Why? Harmful drugs almost always have a known target: only #num("x11.harm_no_targets") have none, against #num("x11.benefit_no_targets") of the helpful ones.]

= Strong labels: models beat the rule
Averages hide a split by kind of harm label. Only #num("tier.cold.abs.share") of the new-drug pairs (#num("tier.cold.abs.pairs") pairs over #num("tier.cold.abs.diseases") diseases) carry a documented contraindication, but these are the strongest labels. Here the embedding models clearly beat the rule, so they do use something about the disease.
#v(0.2cm)
#kbars((
  ("Embedding, plain negatives", "tier.cold.abs.uniform_joint", "model"),
  ("Embedding, harmful negatives", "tier.cold.abs.contra_a050", "model"),
  ("Two-tower, separate heads", "tier.cold.abs.tt_decoupled", "model"),
  ("Rule: fewer known targets", "tier.cold.abs.rule_few_targets", "rule"),
), hi: 0.9, height: 0.8cm) // lint-ok

= Withdrawn drugs: the rule wins
On the #num("tier.cold.withdrawn.share") of new-drug pairs where the harmful drug was withdrawn, a drug-level flag, the rule beats every embedding model. Only the two-tower model with separate heads is higher, and the next slides show why that is not what it seems.
#v(0.2cm)
#kbars((
  ("Embedding, plain negatives", "tier.cold.withdrawn.uniform_joint", "model"),
  ("Embedding, harmful negatives", "tier.cold.withdrawn.contra_a050", "model"),
  ("Two-tower, separate heads", "tier.cold.withdrawn.tt_decoupled", "model"),
  ("Rule: fewer known targets", "tier.cold.withdrawn.rule_few_targets", "rule"),
), hi: 0.9, height: 0.8cm) // lint-ok

= Chatbots need the drug's name
Language models score highest on new drugs (#numto("llm.zeroshot_min", "llm.zeroshot_max")), but only when they can see the drug's name. Hide the name and they fall to #numto("llm.masked_min", "llm.masked_max"), below a counting rule. They recall facts about named drugs; they do not reason from biology.
#kbars((
  ("Qwen3 8B, names visible", "llm.qwen3_8b.zeroshot", "llm"),
  ("MedGemma 2, names visible", "llm.medgemma2_e4b.zeroshot", "llm"),
  ("Gemma 4, names visible", "llm.gemma4_e4b.zeroshot", "llm"),
  ("Qwen3 8B, names hidden", "llm.qwen3_8b.name_masked", "llm"),
  ("MedGemma 2, names hidden", "llm.medgemma2_e4b.name_masked", "llm"),
  ("Gemma 4, names hidden", "llm.gemma4_e4b.name_masked", "llm"),
  ("Rule: fewer known targets", "cmp.prior.few_targets.slice", "rule"),
), hi: 0.9, height: 0.7cm) // lint-ok

= The star reads drugs, not diseases
#cap[One trained model looked best on new drugs: the two-tower model with separate heads (#num("cmp.model.tt_decoupled.slice")). Is it reading the disease? We split its score into a *drug part* (the drug's average score over all diseases) and a *disease part* (what is left).]
#bars("lead", height: 0.8cm)
#cap[The drug part alone keeps almost the whole score; the disease part is a coin flip. Its same-drug score is only #num("tt.cold.decoupled.within_drug"). The same pattern holds on all four new-drug settings.]

= A mechanism score that leaks
#cap[One last idea needs no training: how close are a drug's targets to the disease's genes in the gene-interaction network? But those disease-gene links come from Open Targets, which counts evidence from drugs already used for the disease, so a helpful drug can look close just because it put the gene there.]
#kbars((
  ("As built", "leak.drug.orig.pair_acc", "model"),
  ("Drug evidence removed", "leak.drug.removed.pair_acc", "model"),
  ("Random genes removed (control)", "leak.drug.control.pair_acc", "plain"),
  ("Helpful drugs' genes removed", "leak.helpful.removed.pair_acc", "model"),
), hi: 0.8, height: 0.8cm) // lint-ok
#cap[Pair accuracy on new drugs. Without drug evidence the score loses most of its edge, so it is not mechanism evidence.]

= Can a model see future harm coming?
Some drugs are flagged only later. We use two releases of the Open Targets drug warnings:
+ Train on the *older* release.
+ In the *newer* release, #num("temporal.n_pairs") drug-disease pairs became harmful, from #num("temporal.n_drugs_with_pairs") drugs newly withdrawn or given a boxed warning.
+ For each, pick five look-alike *controls*: same disease, equally connected, never flagged.
+ The *harm score* is how often the model ranks a control above the soon-to-be-harmful pair. One half means the model is blind.

= No model sees it coming
#bars("temporal", height: 0.74cm)
#cap[Harm score. Below the dashed line, the soon-to-be-harmful pair looks _more_ plausible than its controls. Only #num("temporal.n_drugs_with_pairs") drugs carry these pairs, so the error bars are wide.]

= Part 5: Take-aways
#v(2cm)
#text(size: 30pt)[What to remember, and what to check next time.]

= What we found, in five lines
+ *Seen drugs.* A high score hides a shortcut: a rule that never looks at the disease scores higher.
+ *Teaching.* Harmful pairs as wrong answers help one strict check, but our new loss failed its pre-registered test.
+ *New drugs.* Models are ahead of disease-blind rules only on documented contraindications.
+ *Shortcuts.* Chatbots recall names, the star model recognises drugs, and the mechanism score leaks drug evidence.
+ *The future.* No model sees later harm coming.

= A checklist for evaluators
+ *Report a disease-blind rule*, such as counting a drug's known uses. On seen drugs it beat every model we trained.
+ *Do not trust the overall score.* Report the matched score and the same-drug score, and say how many drugs the second covers.
+ *Report results by kind of harm label.* Documented contraindications and drug-level flags behave differently, and an average hides it.
+ *Test on new drugs*, and on harms flagged after the training data were frozen.

= What we did not show
- The labels are imperfect. Against current FDA labels, a strict rule confirmed #numci("labels.fda.harm.strict") of our harm pairs, against #numci("labels.fda.control.strict") of random control pairs. It is a blunt rule, so these are lower bounds.
- Withdrawn and boxed-warning flags belong to the drug, not to one disease.
- The future-harm test rests on #num("temporal.n_drugs_with_pairs") drugs.
- The label-type and leak checks cover one new-drug setting.
- We did not test whether the chatbots saw our labels in training.
- We did not show that models can _never_ learn polarity.

= Where next
Models need evidence that is specific to the disease, for example how a drug changes gene activity in cells compared with how the disease changes it. Matched pairs, a same-drug check and a disease-blind rule are cheap to add to any such work.

#v(1.5cm)
#text(size: 48pt, weight: "bold")[Thank you. Questions?]

= Backup: the five test settings
#jtable("splits", size: 20pt)

= Backup: all models on new drugs
#jtable("full_cold", size: 18pt)

= Backup: accuracy by kind of harm label
#jtable("tiers_cold", size: 18pt)

= Backup: language models
#jtable("llm", size: 20pt)
