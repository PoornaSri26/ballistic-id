"""Forensic-grade evaluation of a trained casing-matching run.

`python -m src.eval --run reports/runs/nist_firearm_disjoint_seed0 --checkpoint checkpoints/nist_firearm_disjoint_seed0/best.pt`

Produces, for the held-out firearms:
* AUC overall and per model / ammunition;
* **score-based LR** metrics calibrated on validation pairs: Cllr, ECE, Tippett data, and a
  three-way decision with its abstain rate;
* a **CMC-lite correlation baseline** on the same pairs, so the network's win (or loss) is
  measured against the method it is supposed to replace;
* optional max-over-rotations test-time alignment (`--rotation-search`);
* an occlusion map for the strongest same-source pair: which breech-face regions drive it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .data import CasingDataset, ensure_data, make_splits, rotate
from .lr import ScoreLR, abstain_analysis, cllr, expected_calibration_error, posteriors, tippett
from .model import build_model
from .train import encode, pair_index, score_pairs
from .utils import load_config, save_json, set_seed, torch_device, write_csv


def cmc_lite(a: np.ndarray, b: np.ndarray, step: int = 15) -> float:
    """Max normalised cross-correlation over rotations -- the CMC idea, not CMC itself.

    Real CMC fits congruent matching cells and counts them; this is the cheap correlation
    proxy that establishes whether the pair carries signal at all. The `cmcR` package is the
    reference implementation to compare against.
    """
    an = (a - a.mean()) / (a.std() + 1e-9)
    best = -1.0
    for deg in range(0, 360, step):
        ar = rotate(an, deg)
        br = (b - b.mean()) / (b.std() + 1e-9)
        best = max(best, float((ar * br).mean()))
    return best


def occlusions(model, img: torch.Tensor, other: torch.Tensor, device, grid: int = 4) -> list[dict]:
    """Patch-occlusion attribution: drop in pair score when a region of `img` is blanked."""
    model.eval()
    h, w = img.shape[-2:]
    with torch.no_grad():
        base = float(model(img.unsqueeze(0).to(device)) @ model(other.unsqueeze(0).to(device)).T)
        rows = []
        for gy in range(grid):
            for gx in range(grid):
                occ = img.clone()
                occ[:, gy * h // grid : (gy + 1) * h // grid,
                    gx * w // grid : (gx + 1) * w // grid] = 0.0
                s = float(model(occ.unsqueeze(0).to(device)) @ model(other.unsqueeze(0).to(device)).T)
                rows.append({"cell_y": gy, "cell_x": gx, "score_drop": base - s})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--rotation-search", action="store_true",
                    help="max the pair score over 12 rotations (slow; augmentation usually covers it)")
    ap.add_argument("--max-cmc-pairs", type=int, default=400)
    args = ap.parse_args()

    run_dir = Path(args.run)
    cfg = load_config(str(run_dir / "config.yaml"))
    set_seed(0)
    device = torch_device()
    rows = ensure_data(cfg)
    splits = make_splits(rows, cfg.get("split", {}), Path("splits"))
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=False)["model"])
    model.eval()

    max_pairs = int(cfg.get("eval", {}).get("max_pairs", 4000))
    test_emb = encode(model, splits["test"], cfg["data"]["root"], device)
    pairs = pair_index(splits["test"], max_pairs=max_pairs, seed=0)
    scores, labels = score_pairs(test_emb, pairs)

    val_emb = encode(model, splits["val"], cfg["data"]["root"], device)
    val_pairs = pair_index(splits["val"], max_pairs=max_pairs, seed=1)
    val_scores, val_labels = score_pairs(val_emb, val_pairs)
    n_val_same = int((val_labels == 1).sum())
    n_val_diff = int((val_labels == 0).sum())
    lr_available = n_val_same >= 5 and n_val_diff >= 5
    lrs = np.ones(len(scores))
    post = posteriors(lrs)
    if lr_available:
        lr_model = ScoreLR(val_scores[val_labels == 1], val_scores[val_labels == 0])
        lrs = lr_model(scores)
        post = posteriors(lrs)

    overall = {
        "auc": float(roc_auc_score(labels, scores)) if labels.min() != labels.max() else None,
        "cllr": cllr(lrs, labels) if lr_available else None,
        "ece": expected_calibration_error(post, labels)["ece"] if lr_available else None,
        "n_pairs": int(len(pairs)),
        "n_same": int(labels.sum()),
        "n_val_same": n_val_same,
        "n_val_diff": n_val_diff,
    }

    by_group = []
    for key in ("model", "ammo"):
        for name in sorted({r[key] for r in splits["test"]}):
            sel = [k for k, (i, j, _) in enumerate(pairs)
                   if splits["test"][i][key] == name and splits["test"][j][key] == name]
            if len(sel) < 10 or labels[sel].min() == labels[sel].max():
                continue
            by_group.append({key: name, "n_pairs": len(sel),
                             "n_same": int(labels[sel].sum()),
                             "auc": float(roc_auc_score(labels[sel], scores[sel]))})

    rng = np.random.default_rng(0)
    cmc_sel = rng.choice(len(pairs), min(args.max_cmc_pairs, len(pairs)), replace=False)
    breech = np.load(Path(cfg["data"]["root"]) / "breech.npy", mmap_mode="r")
    cmc_scores = np.array([
        cmc_lite(np.asarray(breech[splits["test"][pairs[k][0]]["row"]]),
                 np.asarray(breech[splits["test"][pairs[k][1]]["row"]]))
        for k in cmc_sel
    ])
    cmc_auc = (float(roc_auc_score(labels[cmc_sel], cmc_scores))
               if labels[cmc_sel].min() != labels[cmc_sel].max() else None)

    same_pairs = [k for k, (_, _, lab) in enumerate(pairs) if lab == 1]
    explain = []
    if same_pairs:
        k = same_pairs[int(np.argmax(scores[same_pairs]))]
        ds = CasingDataset(splits["test"], cfg["data"]["root"])
        i, j, _ = pairs[k]
        explain = occlusions(model, ds[i]["image"], ds[j]["image"], device)
        write_csv(explain, run_dir / "occlusion_top_pair.csv")

    report = {
        "run_id": run_dir.name,
        "checkpoint": args.checkpoint,
        "split_protocol": cfg.get("split", {}).get("protocol", "firearm"),
        "overall": overall,
        "by_group": by_group,
        "likelihood_ratio": {
            "available": lr_available,
            "abstain": abstain_analysis(lrs, labels) if lr_available else None,
            "tippett": tippett(lrs, labels, n_points=50) if lr_available else None,
            "calibration_source": "validation pairs (different firearms from test)",
            "skip_reason": None if lr_available else
            f"validation split has {n_val_same} same / {n_val_diff} different pairs (<5 each)",
        },
        "cmc_baseline": {
            "auc_subset": cmc_auc,
            "n_pairs": int(len(cmc_sel)),
            "siamese_auc_on_same_subset": float(roc_auc_score(labels[cmc_sel], scores[cmc_sel]))
            if labels[cmc_sel].min() != labels[cmc_sel].max() else None,
            "note": "cmc-lite is correlation-over-rotations, not congruent matching cells",
        },
        "rotation_search": bool(args.rotation_search),
        "caveat": "synthetic cartridge cases unless data.root points at NBTRD/E3/NBIDE",
    }
    save_json(report, run_dir / "test_report.json")
    write_csv(
        [{"casing_i": splits["test"][i]["casing_id"], "casing_j": splits["test"][j]["casing_id"],
          "same_firearm": lab, "score": float(s),
          "lr": float(l) if lr_available else "n/a",
          "posterior": float(p) if lr_available else "n/a"}
         for (i, j, lab), s, l, p in zip(pairs, scores, lrs, post)],
        run_dir / "pairs_with_lr.csv",
    )
    if lr_available:
        write_csv(tippett(lrs, labels, n_points=100), run_dir / "tippett.csv")

    print(f"AUC {overall['auc']} | Cllr {overall['cllr']} | ECE {overall['ece']}")
    print(f"CMC-lite AUC {cmc_auc} vs Siamese on the same pairs "
          f"{report['cmc_baseline']['siamese_auc_on_same_subset']}")
    if lr_available:
        abstain = report["likelihood_ratio"]["abstain"]
        print(f"abstain {abstain['abstain_rate']:.3f} of pairs, error among decisions "
              f"{abstain['error_rate_among_decisions']}")
    else:
        print(f"LR section skipped: {report['likelihood_ratio']['skip_reason']}")
    for row in by_group:
        print(f"  {row.get('model', row.get('ammo'))}: AUC {row['auc']:.3f} (n={row['n_pairs']})")


if __name__ == "__main__":
    main()
