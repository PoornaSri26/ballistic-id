"""Firearm-disjoint training with per-seed aggregation.

`python -m src.train --config configs/nist_firearm_disjoint.yaml`

Protocol details that matter more than the architecture:
* splits are **disjoint by firearm** (asserted), so no pig in the gallery shares a gun with the
  training set;
* the epoch is chosen on validation AUC, never on test -- the reference paper's headline 0.892
  is the *maximum test AUC reached during training*, which is optimistic by construction;
* the split seed is fixed across model seeds, so every seed sees the same test firearms and
  mean ± std is a fair seed-to-seed estimate.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .data import CasingDataset, FirearmBatchSampler, collate, ensure_data, make_splits
from .model import batch_hard_triplet_loss, build_model, count_params
from .utils import (
    git_commit,
    load_config,
    mean_std,
    save_json,
    set_seed,
    sha1_file,
    torch_device,
    write_csv,
)


def encode(model, rows, root, device, *, modality: str = "breech", batch: int = 32) -> np.ndarray:
    ds = CasingDataset(rows, root, modality=modality)
    out = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(ds), batch):
            imgs = torch.stack([ds[i]["image"] for i in range(start, min(start + batch, len(ds)))])
            out.append(model(imgs.to(device)).cpu().numpy())
    return np.concatenate(out)


def pair_index(rows, *, max_pairs: int | None = None, seed: int = 0) -> list[tuple[int, int, int]]:
    """All i<j pairs with the same-firearm label; subsampled if requested."""
    pairs = [(i, j, int(rows[i]["firearm_id"] == rows[j]["firearm_id"]))
             for i in range(len(rows)) for j in range(i + 1, len(rows))]
    if max_pairs and len(pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        pos = [p for p in pairs if p[2] == 1]
        neg = [p for p in pairs if p[2] == 0]
        n_pos = min(len(pos), max_pairs // 2)
        n_neg = min(len(neg), max_pairs - n_pos)
        sel = (list(rng.choice(len(pos), n_pos, replace=False))
               + list(rng.choice(len(neg), n_neg, replace=False)))
        pairs = [pos[k] for k in sel[:n_pos]] + [neg[k] for k in sel[n_pos:]]
    return pairs


def score_pairs(emb: np.ndarray, pairs) -> tuple[np.ndarray, np.ndarray]:
    sims = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    s = np.array([float(sims[i] @ sims[j]) for i, j, _ in pairs])
    y = np.array([lab for _, _, lab in pairs])
    return s, y


def evaluate(model, rows, root, device, *, max_pairs: int = 4000, seed: int = 0) -> dict:
    emb = encode(model, rows, root, device)
    pairs = pair_index(rows, max_pairs=max_pairs, seed=seed)
    s, y = score_pairs(emb, pairs)
    auc = float(roc_auc_score(y, s)) if y.min() != y.max() else float("nan")
    return {"auc": auc, "scores": s, "labels": y, "pairs": pairs, "emb": emb}


def train_one(cfg: dict, seed: int, run_name: str | None = None) -> tuple[Path, dict]:
    started = time.time()
    set_seed(seed)
    device = torch_device()
    rows = ensure_data(cfg)
    splits = make_splits(rows, cfg.get("split", {}), Path("splits"))
    t = cfg["train"]
    m_cfg = cfg.get("model", {})

    run_id = run_name or f"{Path(cfg['_config_path']).stem}_seed{seed}"
    run_dir = Path("reports") / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cfg["_config_path"], run_dir / "config.yaml")
    ckpt_dir = Path("checkpoints") / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    p, k = int(t.get("firearms_per_batch", 6)), int(t.get("casings_per_firearm", 4))
    steps = int(t.get("steps_per_epoch", 20))
    epochs = int(t.get("epochs", 12))
    sampler = FirearmBatchSampler(splits["train"], p=p, k=k, n_batches=steps, seed=seed)
    ds = CasingDataset(splits["train"], cfg["data"]["root"], modality=m_cfg.get("modality", "breech"),
                       train=True)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate)

    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(t.get("lr", 1e-3)),
                            weight_decay=float(t.get("weight_decay", 1e-2)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(t.get("lr", 1e-3)),
                                                total_steps=epochs * steps)

    best = {"auc": -1.0, "epoch": -1}
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in loader:
            emb = model(batch["image"].to(device))
            loss = batch_hard_triplet_loss(emb, batch["firearm"].to(device),
                                           margin=float(t.get("triplet_margin", 0.4)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
        val = evaluate(model, splits["val"], cfg["data"]["root"], device,
                       max_pairs=int(cfg.get("eval", {}).get("max_pairs", 2000)), seed=seed)
        print(f"[{run_id}] epoch {epoch:3d} val AUC {val['auc']:.3f}")
        if val["auc"] > best["auc"] or best["epoch"] == -1:
            best = {"auc": val["auc"], "epoch": epoch}
            torch.save({"model": model.state_dict(), "cfg": cfg},
                       ckpt_dir / "best.pt")

    state = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    test = evaluate(model, splits["test"], cfg["data"]["root"], device,
                    max_pairs=int(cfg.get("eval", {}).get("max_pairs", 4000)), seed=seed)
    write_csv(
        [{"casing_i": splits["test"][i]["casing_id"], "casing_j": splits["test"][j]["casing_id"],
          "same_firearm": lab, "score": float(s)}
         for (i, j, lab), s in zip(test["pairs"], test["scores"])],
        run_dir / f"test_pairs_seed{seed}.csv",
    )
    report = {
        "run_id": run_id, "seed": seed, "config": cfg["_config_path"],
        "git_commit": git_commit(),
        "split_hash": sha1_file(Path("splits") / "split.json"),
        "split_protocol": cfg.get("split", {}).get("protocol", "firearm"),
        "n": {k2: len(v) for k2, v in splits.items()},
        "best_epoch": best["epoch"], "best_val_auc": best["auc"],
        "test_auc": test["auc"], "n_params": count_params(model),
        "wall_seconds": round(time.time() - started, 1),
        "caveat": "synthetic cartridge cases unless data.root points at NBTRD/E3/NBIDE",
    }
    save_json(report, run_dir / "metrics.json")
    print(f"[{run_id}] test AUC {test['auc']:.3f} (best epoch {best['epoch']})")
    return run_dir, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = args.epochs
    seeds = args.seeds or cfg.get("seeds", [0])
    base = args.run_name or Path(args.config).stem
    reports = [train_one(cfg, seed, f"{base}_seed{seed}")[1] for seed in seeds]
    summary = {
        "seeds": seeds,
        "test_auc": mean_std(r["test_auc"] for r in reports),
        "best_val_auc": mean_std(r["best_val_auc"] for r in reports),
        "best_epochs": [r["best_epoch"] for r in reports],
        "split_protocol": reports[0]["split_protocol"],
        "note": "model seed varies; the firearm split is fixed so the test set is identical "
                "across seeds",
    }
    save_json(summary, Path("reports") / "runs" / base / "summary.json")
    print(f"test AUC {summary['test_auc']['mean']:.3f} +- {summary['test_auc']['std']:.3f} "
          f"over {len(seeds)} seeds | best epochs {summary['best_epochs']}")


if __name__ == "__main__":
    main()
