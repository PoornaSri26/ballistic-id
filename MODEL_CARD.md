# Model card — cartridge-case → firearm matching (project 5)

## Intended use
Research system that scores whether two cartridge cases were fired by the same firearm, converts
the score into a calibrated likelihood ratio, and exposes the breech-face regions driving the
score. Intended for benchmark work on NBTRD/E3/NBIDE and for studying LRs, calibration and
explainability in firearm toolmark comparison.

## Not intended for
- Casework, courtroom testimony, or any statement of identity.
- Firearms outside the trained population: 9 mm handguns only in the reference data, no
  homemade or 3D-printed firearms, no damaged or heavily worn specimens.
- Pairs from the same manufacturing batch treated as independent evidence (subclass
  characteristics).

## Training data
Shipped default: synthetic band-pass signatures per firearm with arbitrary casing rotation,
wear drift, dropouts and subclass-correlated consecutive guns — a harness only. Real use: NBTRD
breech-face X3P topography (+ firing-pin impressions), E3 for training, NBIDE for testing.

## Architecture
Siamese convolutional encoder (~80k parameters, matching the published reference scale),
cosine pair score, batch-hard triplet loss with same-model/different-firearm negatives as the
hard cases. Optional max-over-rotations at test time.

## Metrics
AUC overall and per firearm model / ammunition; **Cllr**, ECE, Tippett plot, and a three-way
decision with its abstain rate; CMC-lite correlation baseline on the same pairs; per-seed
mean ± std with the split held fixed.

## Known limitations
1. **Optimistic evaluation is the norm in this literature.** The headline 0.892 is a max over
   test AUC. This repo selects on validation and reports one test number per seed.
2. **Small, narrow data.** 9 mm only, one test dataset, breech faces only. A second modality
   (firing pin, 2D ring-light) is available in the data model but not fused by default.
3. **Unstable training.** Seed variance is large; ≥5 seeds for a claim.
4. **Subclass characteristics.** Consecutively machined parts and some ammunition make
   non-matches look like matches; the synthetic corpus models this crudely.
5. **Inconclusive handling changes everything.** Treating inconclusive as an error versus as a
   decision moves headline accuracy by many points; the abstain rate is reported for that reason.
6. **No LR in the reference paper.** The published work was motivated by score-based LRs but did
   not compute them. This card's LR section is calibrated on validation pairs and must be
   re-calibrated per laboratory, ammunition and examiner population.
7. **CMC baseline sensitivity.** CMC results depend strongly on its calibration; `cmc_lite` here
   is a correlation proxy, not the real algorithm. On the shipped corpus it reaches AUC 0.874
   against the Siamese's 0.779 ± 0.010 on the same pairs — the proxy wins on data this simple,
   which is a statement about the corpus, not about CMC.

## Confidence
`ScoreLR` maps scores to LRs with KDE densities (logistic fallback on small sets); Cllr and ECE
are reported with the abstain band. An LR near 1 must be reported as inconclusive, never as weak
support for a match. On the shipped corpus: Cllr 0.84, ECE 0.23, abstain rate 0.77 with a 5.7%
error rate among the pairs it does decide — the LR layer is meaningfully better than
uninformative (Cllr 1.0) and nowhere near casework.

Cllr follows Brummer & du Preez: each class is averaged separately before the two are averaged,
so an uninformative system scores exactly 1.0. Dividing a sum over all pairs by 2N instead
halves every value and is the standard way to make a poor system look adequate.

## Ethical notes
A false exclusion frees a guilty party; a false inclusion convicts an innocent one. Publish
error rates with confidence intervals, state the inconclusive policy, and say plainly that a
model score is not an identification.
