# How we check the harm labels (fixed before the check was run)

This page is the rule. It was written before any number in it was computed, and the code in `polarity/data/label_audit.py`
records a hash of this file in its output, so a result can always be traced to the exact rule that produced it. If the rule
has to change, change it here first, say why in `docs/decisions.md`, and rerun everything.

## What this check can and cannot say

No clinician and no human annotators are available (DEC-036). So nobody has reviewed the labels, and the paper must not call
them clinically validated. It calls them **database assertions**: statements that a drug is harmful for a disease, taken from
OptimusKG, which took them from DrugCentral, which took them from FDA drug labels.

What we can do is ask whether a second, separately built database says the same. SIDEKICK (Zenodo 10.5281/zenodo.17779317) was
extracted from FDA label text by a different pipeline. When the two agree, two extraction pipelines found the same statement in
the labels. They are not two independent opinions about the drug, because both start from the same label text. So:

* A pair found in both is **corroborated**.
* A pair found in only one is **not corroborated**. That is not the same as wrong: SIDEKICK is small (4,485 rows) and words
  diseases differently, so most true statements will be missing from it. Every rate below is therefore a **lower bound** on how
  many labels are right, never an error rate.
* Nothing in this check changes a label, removes a pair or decides which side is right. There is no adjudication step.

## The matching rule

**Linking.** A SIDEKICK row becomes a pair (drug node, disease node) with the same mapper the release build uses
(`polarity.data.inputs.map_external_labels`): drug by its normalised name (SIDEKICK's RxNorm id is not used), disease by MONDO
cross-reference and then by name. A row that does not link on both ends is counted and dropped, never guessed. The unique linked pairs are the set `S`.

**Strict match.** The release's pair (drug `d`, disease `x`) matches `S` when `(d, x)` is in `S`.

**Lenient match.** The pair matches `S` when `S` holds `(d, y)` for a disease `y` that is `x` itself or **one step** from `x` in
the disease hierarchy (a parent or a child, the `PARENT` edges between disease nodes). One step only: two steps would call
"heart disease" and "cardiac arrhythmia" the same thing.

**Coverage.** Absence from SIDEKICK says nothing about a drug SIDEKICK never mentions, so every rate is also reported on the
pairs it can speak to. A pair is *drug-covered* when its drug has at least one pair in `S`, and *drug-and-disease-covered* when
its disease also appears somewhere in `S`. Rates are reported for every combination of {strict, lenient} and {all pairs,
drug-covered, drug-and-disease-covered}, always with the counts and a 95% Wilson interval. No single number is chosen
afterwards as the headline: the paper quotes the drug-covered strict rate and the drug-and-disease-covered lenient rate side by
side, because they bracket the answer.

## Direction 1: do our labels appear in SIDEKICK?

Population: the pairs of tier `contraindication_abs` in the release (the harm labels that OptimusKG itself asserts). The tiers
`contraindication_rel` and part of `warning_boxed` come from SIDEKICK or from drug-level flags, so checking them against
SIDEKICK would be circular and they are not tested here.

## Direction 2: do SIDEKICK's pairs appear in OptimusKG?

Population: the set `S`. Each pair is put in exactly one group, using OptimusKG's own `CONTRAINDICATION` and `INDICATION` edges
(not the release tiers, which already contain SIDEKICK), in this order:

1. **contraindicated in OptimusKG**: strict match to a `CONTRAINDICATION` edge;
2. **conflict**: strict match to an `INDICATION` edge and not to a `CONTRAINDICATION` edge. SIDEKICK says harmful where OptimusKG
   says it treats. These are listed one by one in `sidekick_conflicts.csv`;
3. **contraindicated, lenient only**: lenient match to a `CONTRAINDICATION` edge;
4. **conflict, lenient only**: lenient match to an `INDICATION` edge (counted, not listed);
5. **new**: none of the above. SIDEKICK adds a harm pair OptimusKG does not have.

Also reported: the same shares among pairs whose drug has at least one OptimusKG `CONTRAINDICATION` edge (the pairs OptimusKG
could have confirmed).

A conflict is a fact to report, not an error to fix. A drug can treat a disease in one setting and be contraindicated in
another, and the two databases may have split the disease differently. Most conflict pairs are in tier `dual_polarity_overlap`,
which the build leaves out of every evaluation denominator. The exception is a pair that OptimusKG itself marks as both an
indication and a contraindication (`relation_conflict`): the build drops those from both sides, and SIDEKICK brings the pair
back as `contraindication_rel`. The check counts them (`optimuskg_itself_marks_both`, and the column of the same name in
`sidekick_conflicts.csv`). It does not move any pair to another tier.

## Consistency check on the code

The release records, for each harm pair, which sources asserted it. The number of `contraindication_abs` pairs whose source
contains `SIDEKICK` must equal the strict count of direction 1 on the same pairs. The output reports both numbers and the run
fails loudly if they differ.

## What the paper may say

"X% (95% interval a to b) of the OptimusKG contraindications on drugs SIDEKICK covers also appear in SIDEKICK, which was
extracted separately from FDA labels; the rest are not shown to be wrong." It may not say the labels are validated, accurate or
clinically reviewed. The number of conflicts is reported as it is.

## Second check, FDA label text (task D9)

The text rule for D9 (what counts as the label *stating* a contraindication: stated, not stated, no US label; strict and
lenient wording) is added to this file as its own section **before D9 is run**, and the output of D9 records the hash of this
file the same way. D9 reads the same FDA text that SIDEKICK and DrugCentral were extracted from, so it widens coverage; it is
not a second opinion either.

## Files

| File | Written by |
|---|---|
| `results/<release>/label_audit/label_audit.json` | `python -m polarity.data.label_audit`: every number above, plus the hash of this rule |
| `results/<release>/label_audit/sidekick_conflicts.csv` | the strict conflicts of direction 2, with names |

## Amendments

* 2026-12-26, after the first run on release 1.0: the paragraph on conflict pairs said they all stay in `dual_polarity_overlap`.
  That was wrong for 15 of the 170 (the pairs OptimusKG itself marks as both, described above); it was corrected and the
  column `optimuskg_marks_both` was added. The matching rule, the populations and the groups are unchanged.

