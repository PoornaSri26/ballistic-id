# Project 5 — Match a cartridge case to the gun that fired it

NIST-style breech-face / firing-pin matching with firearm-disjoint splits, a CMC-lite baseline,
score-based likelihood ratios (Cllr, Tippett, abstain band), and patch-occlusion explanations.

```
python -m src.train --config configs/nist_firearm_disjoint.yaml        # seeds [0,1,2]
python -m src.train --config configs/nist_model_ammo_holdout.yaml      # generalisation stress
python -m src.eval  --run reports/runs/nist_firearm_disjoint_seed0 \
                    --checkpoint checkpoints/nist_firearm_disjoint_seed0/best.pt
```

First run generates 24 firearms × 10 casings (96×96 breech-face topography + 32×32 firing-pin
patches, arbitrary casing rotation, wear drift, dropouts, subclass-correlated consecutive guns)
and `splits/{train,val,test}.csv` + `splits/split.json`.

## Layout

```
src/preprocess.py  X3P reading contract, outlier clip, plane levelling, band-pass,
                   annulus crop, resample (the exact order matters)
src/data.py        synthetic signatures, rotation, firearm/model splits with assertions,
                   P-firearms x K-casings sampler
src/model.py       ~80k-parameter Siamese encoder, batch-hard triplet (same-model negatives)
src/lr.py          score-based LR (KDE + fallback), Cllr, ECE, Tippett, abstain analysis
src/train.py       firearm-disjoint training, val-AUC epoch choice, per-seed aggregation
src/eval.py        AUC per model/ammo, CMC-lite baseline, LR metrics, occlusion map
```

## Real data

**NIST Ballistics Toolmark Research Database (NBTRD)**: open access; cartridge-case studies with
breech-face impressions (3D topography in X3P + 2D reflectance PNG) and firing-pin impressions.
Undamaged handgun specimens only; each study has a metadata sheet.

The comparison paper's datasets: **E3** (2,967 9 mm casings, 297 firearms) for training and
**NBIDE** (144 casings, 12 firearms, 3 models × 4 firearms) for testing. Neither is
redistributable here. Manifest columns are documented in `src/data.py`.

`src/preprocess.read_x3p` raises on purpose: install an X3P reader, convert heights to
micrometres, and run `preprocess_array`. Silent fallbacks here produce plausible-looking
numbers from unlevelled data.

## Protocol

1. **Split by firearm** (asserted). Second protocol: hold out one entire **model + ammo**
   combination — that is the split that predicts field behaviour.
2. **Epoch selection on validation AUC.** The reference paper's 0.892 is the maximum test AUC
   reached *during training* with no validation set; that is optimistic and is not repeated
   here.
3. **Rotation**: casings are arbitrarily rotated. Training uses flips (a legal rotation) and
   `eval.py --rotation-search` maximises the pair score over 12 rotations at test time. State
   which one produced the number.
4. **Baselines**: `cmc_lite` (max normalised cross-correlation over rotations) is computed on
   the same pairs. It is not CMC — real CMC fits congruent matching cells and counts them; use
   the `cmcR` package for the reference implementation.
5. **Likelihood ratios**: KDE (or logistic fallback) calibration of same/different-source scores
   from a held-out set → LR, Cllr, ECE, Tippett plot, and a three-way decision
   (same / different / inconclusive at LR ∈ [0.1, 10]) with the abstain rate. This is the step
   the reference paper did not do and the step that makes the output forensic-grade.
6. **Explainability**: `occlusion_top_pair.csv` shows which breech-face regions drive the
   strongest same-source pair — the cell-level reasoning examiners and CMC already use.
7. **Seeds**: ≥5 for a claim; the ships-with config uses 3. The reference paper showed
   0.764–0.836 AUC across runs for one variant, so variance is not a footnote.

## Reference points

- Siamese/contrastive: mean peak ROC-AUC **0.892 vs 0.867** for CMC on NBIDE, ~80k parameters,
  instant scoring (CMC took 9+ days on 48 CPUs for all NBIDE pairs).
- Human black-box (FBI/Ames-type): cartridge cases ≈ **0.93% false-positive, 1.87%
  false-negative** hard errors, concentrated in a minority of examiners, and highly sensitive
  to how inconclusives are counted.
- Courts want explainable, error-rate-backed evidence. A black-box score alone is not enough.

## About the shipped corpus

Measured on the shipped corpus (24 firearms, `configs/nist_firearm_disjoint.yaml`, 12 epochs,
3 seeds, epoch chosen on validation): Siamese test AUC **0.779 ± 0.010**, Cllr **0.84** (ECE
0.23), and on exactly the same pairs `cmc_lite` AUC **0.874**. The three-way decision abstains
on **77%** of pairs and errs on 5.7% of the rest — informative, nowhere near forensic-grade.

The correlation proxy still wins here, and that ordering is a property of the toy world, not a
result about CMC versus neural matchers. Every second gun shares 62% of its neighbour's
signature (subclass characteristics), so a rotation-search correlation scores subclass twins as
same-source and the network is asked to do the same with less sensitivity; there is no real
wear, engraving variation or examiner-defined inconclusive class. On NBIDE the published
ordering is the opposite (0.892 neural vs 0.867 CMC) with real subclass structure. No number
from this folder should be quoted as a finding.

## Responsible use

This feeds criminal cases. Report error rates with confidence intervals, treat inconclusive as a
legitimate outcome, state that a pair score is not an identification, and never claim coverage of
homemade or 3D-printed firearms.
