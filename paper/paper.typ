// Every number in this paper is read from paper/numbers.json (python -m polarity.paper_numbers); none is typed here, and
// `make paper-lint` fails if one is. Build: make paper. Double-blind: no authors, no repo links.
// The main text is written to be read in layers: the abstract, then the "findings at a glance" list, then one "In short"
// box per section, then the section, then the appendices. The v2.0 draft is paper/archive_draft_v2.typ.
#import "lib.typ": num, numsd, numrange, numci, numto, jtable, jchart, short, terms

#set page(paper: "a4", margin: (x: 2.2cm, y: 2.3cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10pt)
#set par(justify: true, leading: 0.62em, spacing: 0.85em)
#set heading(numbering: "1.", supplement: [Section])
#set document(title: "Cure or Cause? A Reality Check on Polarity Blindness in Drug-Repurposing Models")
#show heading.where(level: 1): set block(above: 1.3em, below: 0.7em)
#set figure(placement: none)
#show figure.caption: set text(size: 9pt)
#let todo(body) = text(fill: rgb("#b00020"))[\[TODO: #body\]]

#align(center)[
  #text(size: 19pt, weight: "bold")[Cure or Cause?] \
  #text(size: 13.5pt, weight: "bold")[A Reality Check on Polarity Blindness in Drug-Repurposing Models] \
  #v(0.35em)
  #text(size: 10.5pt, style: "italic")[Headline scores hide shortcuts, training on known harms helps only partly, and new drugs stay out of reach] \
  #v(0.4em) Anonymous submission
]

#v(0.3em)
#heading(numbering: none, outlined: false)[Abstract]
Computer models suggest existing drugs for new diseases, but a drug that _harms_ a disease can look as promising as one that helps. We test whether current models can tell the two apart, using #num("bench.n_matched_pairs") matched pairs of helpful and harmful drugs built from a biomedical knowledge graph. On drugs seen in training, high scores are matched by a rule that never looks at the disease. Training with known harmful drugs as negative examples helps a strict same-drug check, but a more elaborate loss, tested under a rule we wrote in advance, fails it: it costs too much ranking quality. On new drugs the models beat disease-blind rules only on the strictest labels, documented contraindications; on weaker, drug-level labels a rule that counts targets does as well, and no model flags drugs that were later withdrawn or given boxed warnings. Language models do well only when drug names are visible.

= Introduction <sec-intro>
Drug repurposing means finding new uses for medicines that already exist. Models help by ranking, for each disease, the existing drugs most likely to work. They learn from a network of facts about drugs, genes and diseases, and they are scored on how often they put _known_ uses near the top.

There is a catch. A drug that makes a disease _worse_ often acts on the same biology as one that helps it, so both look equally "related" to the disease. We call a model's ability to tell them apart *polarity*: does the link point towards benefit or towards harm? Suggesting a harmful drug is worse than missing a helpful one, yet the usual scores do not measure polarity. So we ask: *can today's models tell a drug that helps a disease from one that harms it?*

Short answer: not as well as their scores suggest. The findings at a glance, each in its own section:
+ *Seen drugs: a high score hides a shortcut* (@sec-seen). Models score #numto("warm.models_min", "warm.models_max"), but a rule that never looks at the disease scores #num("prior.warm.ind_count.polarity").
+ *Teaching with known harmful drugs helps one strict check; a fancier loss fails our pre-registered test* (@sec-teach).
+ *New drugs: ahead of disease-blind rules only on documented contraindications, and language models rely on names* (@sec-new).
+ *No model sees future harm coming* (@sec-future).
+ *What to do about it* (@sec-discuss): always report disease-blind baselines and strict checks.

#terms[*How to read this paper.* Every section opens with an _In short_ box. Technical details (how the data are split, the model designs, the exact scores, full tables) are in Appendices A to D. Words in _italics_ are defined where they first appear and in the box at the end of @sec-setup.]

= How we test it <sec-setup>
#short[We show a model one disease and two drugs, one that helps and one that harms, and ask which it ranks higher. We repeat this for thousands of pairs, with drugs the model has seen in training and with drugs it has not.]

*The data.* We use OptimusKG @optimuskg, a _knowledge graph_ (a network of facts linking drugs, genes and diseases) with #num("bench.n_drugs") drugs and #num("bench.n_disease_nodes") diseases and related conditions. A drug--disease pair is _helpful_ if the drug is approved for the disease (#num("bench.tier.indication") pairs) and _harmful_ if the drug is listed as a contraindication for it (#num("bench.tier.contraindication_abs") absolute and #num("bench.tier.contraindication_rel") relative pairs), was withdrawn from the market (#num("bench.tier.withdrawn") pairs) or carries a boxed warning (#num("bench.tier.warning_boxed") pairs). Withdrawals and boxed warnings belong to a drug, not to one disease; @app-data explains how we attach them to diseases. These labels are imperfect (@sec-discuss).

*The test and the scores.* For a disease, we pick a helpful and a harmful drug and check whether the model scores the helpful one higher.
- The *overall score* is the share of such comparisons the model gets right, averaged over diseases. One half is a coin flip, one is perfect (technically an AUROC).
- *Pair accuracy* is the same idea on #num("bench.n_matched_pairs") _matched pairs_: a helpful and a harmful drug for the same disease, chosen to be equally well connected in the graph and to have a similar number of known targets, so that popularity alone cannot win.
- Two strict checks. The *matched score* compares only drugs with a similar number of known uses. The *same-drug score* takes drugs that help one disease and harm another and asks how often the model ranks the drug higher where it helps. A score that depends only on the drug, however popular, gets one half on this check.

*Seen and new drugs.* A _seen_ drug is one whose other uses the model saw in training. A _new_ drug is held out completely, which is the real repurposing situation. Our main new-drug test holds out groups of chemically similar drugs so that near-copies cannot leak: #num("bench.cold.n_pairs") matched pairs over #num("cmp.test_diseases") diseases. @app-data lists three more variants.

*The contenders.* Three kinds of model, plus a yardstick.
- *Embedding models* learn a vector for every drug and disease from the graph (RotatE @rotate and ComplEx @complex). They need the drug to be in the graph with some known uses.
- *Two-tower models* use one small network for a drug's chemical structure and targets and another for a disease's genes, so they can score new drugs.
- *Language models* are asked in plain English whether a drug treats a disease. We test three: Qwen3 @qwen3, MedGemma 2 @medgemma2 and Gemma 4 @gemma4.
- *Rules that ignore the disease* are the yardstick. If a model does not beat a rule that never looks at the disease, it has not learned anything about the disease. Our rules count a drug's known uses, count its known targets, or use how connected it is in the graph.

@app-models describes the models in detail. We also trained a negative-sampling grid of #num("grid.total_runs") embedding runs; the training choices are summarised in @sec-teach.

#terms[*Key terms.* _Indication_: an approved use of a drug. _Contraindication_: a condition in which a drug should not be used. _Target_: the protein a drug acts on. _Embedding_: a list of numbers that represents a drug or disease. _Negative example_: a pair the model is taught to score low. _Seed_: one random start of training; "±" is the spread over seeds. _Hits\@10_: how often a disease's known treatments appear in the model's top ten suggestions (the usual repurposing score).]

= Seen drugs: a high score hides a shortcut <sec-seen>
#short[On seen drugs every model scores above #num("warm.models_min"), which looks solved. But a rule that never looks at the disease scores higher. When we compare only drugs with a similar number of known uses, the embedding models fall to chance, and the two-tower models keep some signal.]

@fig-seen shows the overall score on seen drugs. Every trained model scores between #num("warm.models_min") and #num("warm.models_max"). A rule that counts how many diseases a drug is already approved for, and never looks at the disease, scores #num("prior.warm.ind_count.polarity"), higher than every model. In our data a helpful drug usually has many known uses and a harmful one few, so counting is enough.

#figure(jchart("seen"), caption: [Overall score on seen drugs. Embedding models are one training run each, two-tower models the mean of three. The dashed line is a coin flip.]) <fig-seen>

To see what the models learned beyond counting, we compare only drugs with a similar number of known uses (@fig-seen-fair). The rule falls to #num("prior.warm.ind_count.matched_n_ind"), as it must. The embedding models fall with it, to #numto("warm.kge_matched_min", "warm.kge_matched_max"): their high overall score was largely the same shortcut. The two-tower models keep #numto("warm.tt_matched_min", "warm.tt_matched_max"). They see a drug's targets and structure and the disease's genes, which may let them use more than popularity (we did not test this).

#figure(jchart("seen_fair"), caption: [The same models after matching on the number of known uses.]) <fig-seen-fair>

*Take-away.* On seen drugs a high overall score says little. The matched score is the one to trust.

= Teaching with known harmful drugs <sec-teach>
#short[The obvious fix is to show the model known harmful pairs as examples of wrong answers. This clearly raises the same-drug score (seen drugs #num("kge.warm.uniform_joint.within_drug") to #num("kge.warm.contra_a050.within_drug"), new drugs #num("kge.cold.uniform_joint.within_drug") to #num("kge.cold.contra_a050.within_drug")) at little or no cost to ranking. A more elaborate loss that we designed fails a rule written in advance: it moves some harmful drugs out of the top ten but loses too much ranking quality.]

A model learns by comparing true facts with made-up _negative examples_, and the choice of negatives matters. Usually every pair that is not a known helpful pair counts as a negative. We tried *harmful-drug negatives*: half of the negative examples are known harmful pairs, so the model is told directly that these are wrong. @fig-within shows the same-drug score for the embedding models. It rises from #num("kge.warm.uniform_joint.within_drug") to #num("kge.warm.contra_a050.within_drug") on seen drugs and from #numsd("kge.cold.uniform_joint.within_drug") to #numsd("kge.cold.contra_a050.within_drug") on new drugs. The ranking score does not change on new drugs (Hits\@10 #numsd("kge.cold.uniform_joint.hits10") against #numsd("kge.cold.contra_a050.hits10")) and drops a little on seen drugs (#num("kge.warm.contra_minus_uniform.hits10")). The check covers only the #num("within.n_drugs_cold") new drugs that help one disease and harm another.

#figure(jchart("within"), caption: [Same-drug score of the embedding models. Seen drugs are one run each, new drugs the mean of three.]) <fig-within>

This is a real but partial gain. It shows most on the cleanest labels: on pairs with a documented contraindication, pair accuracy on new drugs rises from #num("tier.cold.abs.uniform_joint") to #num("tier.cold.abs.contra_a050") (@sec-new). Across all pairs on new drugs the overall score hardly moves (#numsd("kge.cold.uniform_joint.polarity") to #numsd("kge.cold.contra_a050.polarity")) and neither does the score matched on how connected the drugs are (#numsd("kge.cold.uniform_joint.matched_degree") to #numsd("kge.cold.contra_a050.matched_degree")). Harmful-drug negatives teach the model something disease-specific, but not enough to make its suggestions safe (@sec-new).

*Our new loss.* We then designed a more elaborate loss that scores helpful and harmful pairs separately and brings the harmful examples in gradually. _Before_ running it we wrote down a pass/fail rule, compared with the best simple harmful-drug baseline. The loss had to either raise the same-drug score by at least #num("gate.margin") without lowering the degree-matched score, or cut the share of harmful drugs in the top ten by at least that much; keep Hits\@10 within #num("gate.hits_tol"); and show its gain in at least two of three seeds. Over three seeds the same-drug score moved by #num("gate.diff.within_drug") (not enough) and the degree-matched score by #num("gate.diff.matched_degree"). The share of harmful drugs in the top ten fell by #num("gate.diff.harm10") (enough, and consistent across seeds), but Hits\@10 fell by #num("gate.diff.hits10"), far beyond what the rule allowed. The verdict is #raw(num("gate.verdict")): we report a negative result. The loss pushes some harmful drugs out of the top ten but wrecks ranking, while simple harmful-drug negatives give the same-drug gain without that cost.

*Two other ideas.* Plain negatives, with three seeds, reach an overall score of #numsd("kge.cold.uniform_joint.polarity") on new drugs; harmful-drug negatives and our loss differ from that by #num("kge.cold.contra_minus_uniform.polarity") and #num("kge.cold.proposed_minus_uniform.polarity"), about the size of the seed spread. Giving the model a separate scoring head for harm raised RotatE's overall score on new drugs from #num("heads.rotate.cold.ind.polarity") to #num("heads.rotate.cold.diff.polarity") but cut Hits\@10 from #num("heads.rotate.cold.ind.hits10") to #num("heads.rotate.cold.diff.hits10"), and lowered it for ComplEx (@app-results).

= New drugs <sec-new>
#short[Overall, trained models are not clearly better than rules that ignore the disease, but that average mixes label types. On documented contraindications the embedding models beat the rules; on drug-level labels (withdrawn drugs) they do not. Language models do best, but only when they can see the drug name, so they recall facts about named drugs rather than reason from biology. The one trained model that looked good was recognising certain drugs.]

@fig-new compares everything on the same #num("cmp.slice_pairs") matched pairs from the new-drug test, the set the language models were scored on (@app-metrics explains why this needs care; @app-results has all #num("bench.cold.n_pairs") pairs). The score is pair accuracy.

#figure(jchart("new_pairs"), caption: [Pair accuracy on new drugs, on the #num("cmp.slice_pairs") pairs the language models were scored on. Trained models are the mean of three seeds; the dashed line is a coin flip.]) <fig-new>

*Trained models and rules.* The plain embedding model scores #numci("cmp.model.uniform_joint.slice"), and a rule that just prefers drugs with fewer known targets scores #numci("cmp.prior.few_targets.slice"). On average the models do not clearly beat the rule. The rule works because of a quirk in the data: #num("x11.harm_no_targets") of the harmful drugs in the matched pairs have no known target, against #num("x11.benefit_no_targets") of the helpful ones. We attached withdrawal and boxed-warning flags to diseases through shared targets, so harmful drugs nearly always have a target. Any benchmark built this way has the same quirk.

*Which labels?* The average hides a split by kind of harm label (@fig-tiers; all numbers on all #num("bench.cold.n_pairs") new-drug pairs). Only #num("tier.cold.abs.share") of the pairs, #num("tier.cold.abs.pairs") over #num("tier.cold.abs.diseases") diseases, carry a documented contraindication. There the embedding models score #num("tier.cold.abs.uniform_joint") with plain negatives, #num("tier.cold.abs.contra_a050") with harmful-drug negatives and #num("tier.cold.abs.proposed") with our loss, against #num("tier.cold.abs.rule_few_targets") for the fewer-targets rule: they do use something about the disease. On the #num("tier.cold.withdrawn.share") of pairs whose harmful drug was withdrawn, the rule scores #num("tier.cold.withdrawn.rule_few_targets"), above every embedding model (#numto("tier.cold.withdrawn.kge_min", "tier.cold.withdrawn.kge_max")). Only the two-tower model with separate heads is higher (#num("tier.cold.withdrawn.tt_decoupled")), and we show below that it is mostly a per-drug effect. So the weakest labels, drug-level flags carried to diseases through shared targets, are where a rule is hardest to beat. This is one new-drug setting, and the contraindication group is small.

#figure(jchart("tiers"), caption: [Pair accuracy on new drugs by kind of harm label. "Embedding, plain" and "embedding, harmful" are the embedding model with plain and with harmful-drug negatives; "two-tower" has separate heads; the rule prefers the drug with fewer known targets. Models are the mean of three seeds. The dashed line is a coin flip.]) <fig-tiers>

*Language models.* With drug names visible the language models reach #numto("llm.zeroshot_min", "llm.zeroshot_max"), the best result in the figure, though the intervals of the top rows overlap. With names hidden they fall to #numto("llm.masked_min", "llm.masked_max"), below the plain embedding model and the fewer-targets rule. Adding graph facts to the prompt does not help (@app-results). So their signal is knowledge about named drugs, not the graph. Part of our labels come from public drug databases that a language model may have seen in training; we did not test for that.

*The lead that vanished.* One trained model stands out in @fig-new: the two-tower model with separate heads, at #numci("cmp.model.tt_decoupled.slice"). Its overall score on new drugs is #numsd("tt.cold.decoupled.polarity"). Three checks show this is about the drug, not the disease (@fig-lead). Its Hits\@10 is only #numsd("tt.cold.decoupled.hits10"), so it can barely find a disease's real treatments. Its same-drug score is #numsd("tt.cold.decoupled.within_drug"), close to a coin flip. And if we replace each score by the drug's average score over all diseases, we keep #numsd("x11.decoupled.drug_only"), while what is left after removing that average gives #numsd("x11.decoupled.disease_part"). Part of the drug effect is the no-target quirk above. The rest is a per-drug effect that we also see after keeping only drugs with targets (#numsd("x11.decoupled.both_have_targets")), against #num("x11.prior_few_targets_both") for the fewer-targets rule. We repeated the check on the three other new-drug settings, with three seeds each. The pattern is the same: the overall score is #numto("x11.others.polarity_min", "x11.others.polarity_max"), the drug part alone gives #numto("x11.others.drug_only_min", "x11.others.drug_only_max"), what is left gives #numto("x11.others.disease_part_min", "x11.others.disease_part_max"), and the same-drug score is #numto("x11.others.within_drug_min", "x11.others.within_drug_max"). On two of the three settings the model still scores above the fewer-targets rule overall, so the rule is not the whole story, but what it adds is again about the drug, not the disease.

#figure(jchart("lead"), caption: [Where the decoupled two-tower model's score comes from (new drugs, mean of three seeds).]) <fig-lead>

*A mechanism-based score.* As a last check we used no training at all: how close a drug's targets are to the disease's genes in the gene-interaction network @guney. It scores #numci("prox.cold.closest.polarity") overall on the #num("prox.cold.scorable") of #num("prox.cold.total") new-drug test pairs whose drugs have targets, but the fewer-targets rule scores #num("prox.cold.few_targets.polarity") on the same pairs, and the signal sits in direct overlap with the disease's genes. That raises a worry: our disease--gene lists are Open Targets associations @opentargets, which count evidence from drugs approved or tested for the disease, so a helpful drug can look close to a disease because it put the gene there. We recomputed every association without that evidence (Open Targets release #num("leak.release"), #num("leak.diseases_checked") of our diseases). It removes #num("leak.share_need_drug") of our edges and lowers the pair accuracy of the score from #numci("leak.drug.orig.pair_acc") to #numci("leak.drug.removed.pair_acc"); removing as many random genes instead leaves #num("leak.drug.control.pair_acc"). Removing every gene that a known helpful drug targets takes it to #numci("leak.helpful.removed.pair_acc"), a coin flip. So much of the score's edge comes from drug evidence, and we do not present it as mechanism evidence.

= Future harm <sec-future>
#short[We asked whether models trained on older data can flag drugs that regulators flagged later. None can: the embedding models rank the soon-to-be-flagged pairs as _more_ plausible than similar unflagged pairs, and the others are at chance.]

We compare an older and a newer release of the Open Targets @opentargets drug-warning data. #num("temporal.n_pairs") drug--disease pairs became harmful only in the newer release (#num("temporal.n_flagged_withdrawn") drugs withdrawn and #num("temporal.n_flagged_boxed") given a boxed warning were newly flagged, of which #num("temporal.n_drugs_with_pairs") produce pairs). For each pair we pick five controls: same disease, a drug that is as well connected and shares targets with the disease's drugs (so is equally plausible) and was never flagged. This gives #num("temporal.n_queries") queries over #num("temporal.n_diseases") diseases. The _harm score_ is the chance that a model ranks a control above the soon-to-be-harmful pair. One half means the model is blind; below one half means it finds the soon-to-be-harmful pair _more_ plausible.

#figure(jchart("temporal"), caption: [Harm score on the temporal test (new-drug models, mean of three seeds). The dashed line means the model is blind.]) <fig-temporal>

The embedding models sit at #numto("temporal.cold.kge_min", "temporal.cold.kge_max"), below one half, which we attribute to the pairs sharing targets with indicated drugs by construction. The two-tower models and the rules are close to one half. Training with harmful-drug negatives does not help. The intervals are wide, because only #num("temporal.n_drugs_with_pairs") flagged drugs carry the pairs: for example #numci("temporal.cold.degree_prior.ci") for the graph-degree rule.

= What to take away <sec-discuss>
*For anyone evaluating drug-repurposing models.*
+ Report a rule that ignores the disease, such as the count of a drug's known uses. On seen drugs it beat every model we trained.
+ Do not trust the overall score. Report the matched score and the same-drug score, and say how many drugs the latter covers.
+ Report results by kind of harm label. Documented contraindications and drug-level flags (withdrawn, boxed warning) behave differently, and a single average hides it.
+ Test on new drugs, and on harms flagged after the training data were frozen.

*What we did and did not show.* We did not show that models can _never_ learn polarity: the two-tower models keep real signal on seen drugs, and harmful-drug negatives raise the same-drug score even on new drugs. We showed that the usual overall score cannot reveal this, that on new drugs the models are ahead of disease-blind rules only on documented contraindications, and that our attempt at a better loss failed.

*Limitations.*
- The labels are imperfect. In a check of #num("labels.fda.pairs") sampled harm pairs against current US drug labels, #numci("labels.fda.harm.strict") of those whose drug has a label state the disease as a contraindication under a strict rule, against #numci("labels.fda.control.strict") of random control pairs. The rule is blunt, so these are lower bounds, and a miss proves nothing.
- Withdrawals and boxed warnings are flags on drugs, attached to diseases by shared targets, so they mark plausible-but-unsafe candidates, not documented contraindications.
- The temporal test rests on #num("temporal.n_drugs_with_pairs") drugs; embedding results on seen drugs are single runs; the results by label type and the leakage check cover one new-drug setting, and the drug-level check covers all four but only for the separate-heads two-tower model; the same-drug score covers only #num("within.n_drugs_cold") new drugs.
- The leakage check uses the current Open Targets release, which can differ from the one the benchmark was built on: #num("leak.share_in_ot") of our edges are still in it, and #num("leak.diseases_checked") of the matched-pair diseases could be checked.

*Where next.* Models need evidence that is specific to a disease, for example how a drug changes gene activity in cells compared with how the disease changes it. Our tests, in the form of matched pairs, a same-drug check and a disease-blind baseline, are cheap to add to any such work.

*Related work.* Graph foundation models such as TxGNN @txgnn rank drugs as potential indications and contraindications. Failed assays and clinical trials have been used as hard negatives for knowledge-graph repurposing models @pharmacologykg, and adaptive, curriculum-style negative sampling has been proposed for inductive knowledge-graph completion @arns. Leakage between training and test sets, and test sets that do not resemble real use, can inflate biomedical link-prediction scores @leakage (that study found no evidence that node degree alone drove predictions), and topological and study-bias shortcuts do so for protein--protein interaction data @bernett. Language models have been combined with graph paths for repurposing @kpaths @drugreason. Signed-graph models use negative links for drug repositioning @signaware, and PAMR @pamr predicts the sign of chemical--gene interactions with a conflict-aware sampling strategy, close in spirit to our harmful-drug negatives. The closeness of a drug's targets to a disease's genes in the interaction network @guney is the idea behind our mechanism-based score. Our work asks the narrower polarity question for drug--disease pairs and adds the strict checks and the temporal test.

*Reproducibility.* Every number is read from the result files by `polarity.paper_numbers`, which records the file and path of each, and `make paper-lint` fails on a stale numbers file or a typed number. The data are OptimusKG and Open Targets; licences are in the datasheet. Code is released through an anonymised archive.

#bibliography("refs.bib", style: "ieee", title: [References])

// ------------------------------------------------------------------------------------------------ appendices
#counter(heading).update(0)
#set heading(numbering: "A.", supplement: [Appendix])

= Data and splits <app-data>
*Labels.* Helpful pairs are the indications in OptimusKG @optimuskg. Harmful pairs come from four kinds of label (counts in @sec-setup). Absolute contraindications are mostly OptimusKG's own, which derive from DrugCentral @drugcentral; relative ones come from SIDEKICK @sidekick, which reads contraindications from FDA drug labels. Withdrawals and boxed warnings are drug-level flags carried by OptimusKG's drug records, and we extend the withdrawn list with ChEMBL @chembl. A flagged drug is attached to a disease only when drugs approved for that disease share a pharmacological target with it. Pairs that carry both a helpful and a harmful label are left out of training and testing; an unknown pair is never treated as safe.

*Matched pairs.* For each disease we pair a helpful drug with a harmful drug of similar graph degree (within a set caliper) and similar number of known targets. There are #num("bench.n_matched_pairs") pairs over all splits. The automated leakage checks all pass (flag in the release manifest: #num("bench.leakage_all_pass")).

*Splits.* A split decides which pairs the model may see in training. Each row of the table is one test setting; "what the model has never seen" is held out of training and validation entirely.
#figure(jtable("splits"), kind: table, caption: [The five test settings. The two rightmost columns are overall scores of rules that never look at the disease; "counts known uses" has no information on unseen drugs, so it scores a coin flip there. Test pairs are matched pairs.])
All trained models were run on seen drugs and on the Tanimoto new-drug setting. The embedding models were also run once on each of the other three new-drug settings (not shown in the main text), and the separate-heads two-tower model three times on each, for the drug-level check. The rules and the mechanism score cover all five.

= Models <app-models>
*Embedding models.* RotatE @rotate and ComplEx @complex, written in plain PyTorch, with vectors of dimension #num("grid.dim"), trained for at most #num("grid.epochs") epochs with #num("grid.n_neg") negative examples per true fact and early stopping on a validation split. The negative-sampling grid varies where negatives come from (uniform, or part known harmful pairs), how many (the fraction of harmful negatives), whether the fraction is fixed or phased in, and whether they enter every batch or only the helpful-pair stream. #num("grid.stage1.cells") cells were run once, then #num("grid.stage2.cells") promoted cells and #num("grid.proposed.cells") variants of our loss with three seeds each.

*Our loss.* A decoupled curriculum loss: separate terms for the background graph, the helpful pairs and the harmful pairs, with the share of harmful negatives inside the helpful-pair term raised gradually. The pass/fail rule was fixed in code before any run.

*Two-tower models.* One tower maps a drug's fingerprint and signed target actions to a vector, the other maps a disease's genes to a vector; hidden size #num("tt.cfg.hidden"), output size #num("tt.cfg.out_dim"), up to #num("tt.cfg.epochs") epochs, learning rate #num("tt.cfg.lr"), #num("tt.cfg.neg_per_pos") negatives per positive. Three variants: indications only; harmful pairs also as negatives (joint); and separate indication and harm heads (decoupled), scoring a pair as the indication score minus the harm score.

*Language models.* Qwen3 8B, MedGemma 2 (4B) and Gemma 4 (E4B), asked whether a drug treats a disease; the score is the log-odds of "yes" against "no", with no text generated. Regimes: names visible, graph facts added, and names hidden.

*Rules.* Each ranks drugs by one number and never looks at the disease: number of known uses, number of known harmful uses, graph degree, number of known targets.

= Scores in detail <app-metrics>
*Overall score.* For each disease, the AUROC of "helpful drug scores above harmful drug", averaged over diseases. Intervals are percentile bootstrap over diseases; "±" is the standard deviation over seeds.

*Pair accuracy.* On the matched pairs, per disease the share of pairs where the helpful drug scores higher (a tie counts half), averaged over diseases. The language-model code and the evaluation code use this same formula. The language models were scored on a slice of #num("cmp.slice_pairs") of the matched pairs (#num("cmp.slice_diseases") diseases), balanced across four groups, so it holds more rare-disease pairs (#num("cmp.slice_share.rare_disease") against #num("cmp.test_share.rare_disease")). We scored every other model on exactly the slice; they score within a few hundredths of their accuracy on all pairs, so the slice is a fair place to compare.

*Matched score.* The overall score computed inside bins of one drug property (degree, or number of known uses), so a score that depends only on that property is at one half. It is undefined where the property is constant, for example known uses of unseen drugs.

*Same-drug score.* For each drug that helps one disease and harms another, the share of such disease pairs in which the drug's percentile rank is higher where it helps, averaged over drugs. A drug-level score gets one half only if every disease ranks the same candidate drugs.

*Harm score (temporal test).* The chance that a control pair is scored above a soon-to-be-harmful pair, with intervals that resample the flagged drugs.

= Full results <app-results>
#figure(jtable("full_warm"), kind: table, caption: [Seen drugs. Embedding models: one run (no spread); two-tower: mean ± sd over three seeds.])
#figure(jtable("full_cold"), kind: table, caption: [New drugs (chemically similar groups held out), mean ± sd over three seeds.])
#figure(jtable("heads"), kind: table, caption: [Separate scoring heads, new drugs, one seed each.])
#figure(jtable("llm"), kind: table, caption: [Language models: pair accuracy on the probe slice with intervals over diseases.])
#figure(jtable("llm_vs_models"), kind: table, caption: [Pair accuracy on the language-model pairs and on all new-drug test pairs.])
#figure(jtable("tiers_cold"), kind: table, caption: [Pair accuracy on new drugs by kind of harm label. Embedding models and two-tower models: mean of three seeds. "Relative contra-indication" has too few pairs to read.])
#figure(jtable("tiers_warm"), kind: table, caption: [The same on seen drugs. Embedding models: one run each; two-tower models: mean of three seeds.])
