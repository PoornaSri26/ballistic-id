"""Synthetic cartridge-case impressions (breech face + firing pin) and firearm-disjoint splits.

Real data contract
------------------
NIST Ballistics Toolmark Research Database (NBTRD): open access, cartridge-case studies with
**breech-face impressions** (3D topography in X3P plus 2D reflectance PNG) and **firing-pin
impressions**. Restricted to undamaged handgun specimens; each study ships a metadata sheet.
Column layout expected here (`index.csv`):

    casing_id, firearm_id, model, ammo, study, consecutive_group, rotate_deg rows...

The reference comparison paper's datasets: **E3** (2,967 9 mm casings, 297 firearms, 9-10
casings each) for training and **NBIDE** (144 casings, 12 firearms, 3 models x 4 firearms) for
testing. Neither is redistributable here, so this module generates signatures with the same
structure: per-firearm toolmark signature, arbitrary casing rotation, wear drift, subclass
correlation between consecutively machined firearms.

Splitting rule: **firearm** -- all casings from one gun land in the same fold, and a second
protocol holds out an entire model+ammo combination. Anything else leaks.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import save_json, sha1_file, write_csv

MODELS = ("pistol-A", "pistol-B", "revolver-C")
AMMO = ("9mm-fmj", "9mm-jhp")


# ---------------------------------------------------------------------------
# signature synthesis
# ---------------------------------------------------------------------------


def band_limited(shape: tuple[int, int], rng: np.random.Generator,
                 lo: float = 0.04, hi: float = 0.30) -> np.ndarray:
    """Isotropic band-pass random field: the fine toolmark texture after form removal."""
    noise = rng.normal(size=shape)
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    filt = np.exp(-0.5 * ((r - lo) / max(1e-6, (hi - lo) / 2.0)) ** 2)
    field = np.real(np.fft.ifft2(np.fft.fft2(noise) * filt))
    field -= field.mean()
    return (field / (field.std() + 1e-9)).astype(np.float32)


def _bilinear(img: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    h, w = img.shape
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    wy = np.clip(ys - y0, 0, 1)
    wx = np.clip(xs - x0, 0, 1)
    return (
        img[y0, x0] * (1 - wy) * (1 - wx)
        + img[y0, x1] * (1 - wy) * wx
        + img[y1, x0] * wy * (1 - wx)
        + img[y1, x1] * wy * wx
    )


def rotate(img: np.ndarray, deg: float) -> np.ndarray:
    """Rotate about the centre with edge clamping.

    Cartridge cases arrive at an arbitrary rotation; the model must either see rotations as
    augmentation or search over them at test time (see `train.py` / `eval.py`).
    """
    h, w = img.shape
    c = (h - 1) / 2.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    y0, x0 = yy - c, xx - c
    t = np.deg2rad(deg)
    ct, st = np.cos(t), np.sin(t)
    ys = ct * y0 + st * x0 + c
    xs = -st * y0 + ct * x0 + c
    return _bilinear(img, np.clip(ys, 0, h - 1), np.clip(xs, 0, w - 1))


def _aperture_mask(shape, rng, centre=(0.5, 0.5), radius=0.16):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    yy /= shape[0]
    xx /= shape[1]
    return ((yy - centre[0]) ** 2 + (xx - centre[1]) ** 2) > radius ** 2


def build_synthetic(
    root: str | Path,
    *,
    n_firearms: int = 24,
    casings_per_firearm: int = 10,
    size: int = 96,
    pin_size: int = 32,
    seed: int = 0,
) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    signatures: Dict[str, np.ndarray] = {}
    firearms: List[dict] = []
    for i in range(n_firearms):
        # Guns leave the factory in consecutive pairs, so every second firearm shares the
        # model (and therefore the machining) of the one before it. Cycling the model every
        # gun instead would make the subclass branch below unreachable dead code.
        model = MODELS[(i // 2) % len(MODELS)]
        ammo = AMMO[i % len(AMMO)]
        study = f"S{i // 6}"
        prev_id = f"F{i - 1:03d}" if i > 0 else None
        if prev_id and firearms[-1]["model"] == model and i % 2 == 1:
            # subclass characteristics: consecutively machined parts share most of the pattern
            sig = 0.62 * signatures[prev_id] + 0.78 * band_limited((size, size), rng)
            group = firearms[-1]["consecutive_group"]
        else:
            sig = band_limited((size, size), rng)
            group = f"G{i:03d}"
        sig = (sig - sig.mean()) / (sig.std() + 1e-9)
        signatures[f"F{i:03d}"] = sig.astype(np.float32)
        firearms.append({"firearm_id": f"F{i:03d}", "model": model, "ammo": ammo,
                         "study": study, "consecutive_group": group})

    breech = np.zeros((n_firearms * casings_per_firearm, size, size), dtype=np.float32)
    pins = np.zeros((n_firearms * casings_per_firearm, pin_size, pin_size), dtype=np.float32)
    rows: List[dict] = []
    k = 0
    for f in firearms:
        sig = signatures[f["firearm_id"]]
        for c in range(casings_per_firearm):
            deg = float(rng.uniform(0, 360))
            wear = 1.0 + float(rng.normal(0, 0.06))
            casing = rotate(sig, deg) * wear
            casing += rng.normal(0, 0.12, casing.shape).astype(np.float32)
            # dropouts: damaged / poorly scanned regions
            casing *= _aperture_mask(casing.shape, rng, radius=float(rng.uniform(0.10, 0.18)))
            casing *= _aperture_mask(casing.shape, rng, centre=(0.18, 0.82), radius=0.08)
            breech[k] = (casing - casing.mean()) / (casing.std() + 1e-9)

            oy, ox = rng.integers(0, size - pin_size, 2)
            pin = sig[oy : oy + pin_size, ox : ox + pin_size].copy()
            pin += rng.normal(0, 0.25, pin.shape).astype(np.float32)
            pins[k] = (pin - pin.mean()) / (pin.std() + 1e-9)
            rows.append({"casing_id": f"CANT{k:05d}", "firearm_id": f["firearm_id"],
                         "model": f["model"], "ammo": f["ammo"], "study": f["study"],
                         "consecutive_group": f["consecutive_group"],
                         "rotate_deg": round(deg, 2), "row": k})
            k += 1

    np.save(root / "breech.npy", breech)
    np.save(root / "firing_pin.npy", pins)
    write_csv(rows, root / "index.csv")
    save_json({"n_firearms": n_firearms, "casings_per_firearm": casings_per_firearm,
               "models": list(MODELS), "ammo": list(AMMO), "size": size,
               "pin_size": pin_size, "seed": seed}, root / "meta.json")


def load_index(root: str | Path) -> List[dict]:
    with open(Path(root) / "index.csv", "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["row"] = int(r["row"])
        r["rotate_deg"] = float(r["rotate_deg"])
    return rows


def ensure_data(cfg: dict) -> List[dict]:
    root = Path(cfg["data"]["root"])
    if not (root / "index.csv").exists():
        print(f"[data] no manifest at {root} -> generating synthetic cartridge cases")
        build_synthetic(root,
                        n_firearms=int(cfg["data"].get("n_firearms", 24)),
                        casings_per_firearm=int(cfg["data"].get("casings_per_firearm", 10)),
                        size=int(cfg["data"].get("size", 96)),
                        seed=int(cfg["data"].get("seed", 0)))
    return load_index(root)


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------


def make_splits(rows: Sequence[dict], cfg: dict, out_dir: str | Path) -> Dict[str, List[dict]]:
    """Firearm-disjoint train/val/test, plus an optional held-out model+ammo test protocol."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = cfg.get("protocol", "firearm")
    rows = list(rows)

    if protocol == "firearm":
        firearms = sorted({r["firearm_id"] for r in rows})
        rng = np.random.default_rng(int(cfg.get("seed", 0)))
        perm = rng.permutation(len(firearms))
        firearms = [firearms[i] for i in perm]
        # Both held-out folds need **at least 2 firearms**: a single-firearm fold contains only
        # same-source pairs, so validation AUC is undefined and LR calibration has no
        # different-source scores at all.
        if len(firearms) < 6:
            raise ValueError("need >= 6 firearms for a firearm-disjoint train/val/test split")
        n_test = max(2, int(round(0.25 * len(firearms))))
        n_val = max(2, int(round(0.15 * len(firearms))))
        test_ids = set(firearms[:n_test])
        val_ids = set(firearms[n_test : n_test + n_val])
        train_ids = set(firearms[n_test + n_val :])
        splits = {
            "train": [r for r in rows if r["firearm_id"] in train_ids],
            "val": [r for r in rows if r["firearm_id"] in val_ids],
            "test": [r for r in rows if r["firearm_id"] in test_ids],
        }
    elif protocol == "model_ammo":
        combos = sorted({(r["model"], r["ammo"]) for r in rows})
        held = combos[int(cfg.get("heldout_index", -1))]
        splits = {
            "train": [r for r in rows if (r["model"], r["ammo"]) != held],
            "val": [r for r in rows if (r["model"], r["ammo"]) == held][::2],
            "test": [r for r in rows if (r["model"], r["ammo"]) == held][1::2],
        }
        held = {"model": held[0], "ammo": held[1]}
    else:
        raise ValueError(f"unknown protocol {protocol!r}")

    groups = {k: {r["firearm_id"] for r in v} for k, v in splits.items()}
    for a in ("train", "val", "test"):
        for b in ("train", "val", "test"):
            if a < b:
                assert not (groups[a] & groups[b]), f"firearm leak between {a} and {b}"
    if min(len(v) for v in splits.values()) == 0:
        raise ValueError("empty split: check the protocol and the corpus size")

    manifest = {
        "protocol": protocol,
        "n": {k: len(v) for k, v in splits.items()},
        "firearms": {k: sorted(groups[k]) for k in groups},
        "hash": {},
        "note": "never report a pair score where both casings came from one training firearm",
    }
    if protocol == "model_ammo":
        manifest["heldout"] = held
    for name, rs in splits.items():
        path = out_dir / f"{name}.csv"
        write_csv([{"casing_id": r["casing_id"], "firearm_id": r["firearm_id"],
                    "model": r["model"], "ammo": r["ammo"]} for r in rs], path)
        manifest["hash"][name] = sha1_file(path)
    save_json(manifest, out_dir / "split.json")
    return splits


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------


class CasingDataset(Dataset):
    def __init__(self, rows, root, *, modality: str = "breech", train: bool = False):
        self.rows = list(rows)
        self.root = Path(root)
        self.modality = modality
        self.arr = np.load(self.root / ("breech.npy" if modality == "breech" else "firing_pin.npy"),
                           mmap_mode="r")
        self.train = train
        self.firearm_ix = {f: i for i, f in enumerate(sorted({r["firearm_id"] for r in rows}))}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = np.array(self.arr[r["row"]], dtype=np.float32, copy=True)  # mmap is read-only
        img = torch.from_numpy(img).unsqueeze(0)
        if self.train and torch.rand(1).item() < 0.5:      # mirror is a legitimate rotation
            img = torch.flip(img, dims=[2])
        return {"image": img, "firearm": torch.tensor(self.firearm_ix[r["firearm_id"]],
                                                      dtype=torch.long),
                "meta": {"casing_id": r["casing_id"], "firearm_id": r["firearm_id"],
                         "model": r["model"], "ammo": r["ammo"],
                         "consecutive_group": r["consecutive_group"]}}


def collate(batch: Sequence[dict]) -> dict:
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "firearm": torch.stack([b["firearm"] for b in batch]),
        "meta": [b["meta"] for b in batch],
    }


class FirearmBatchSampler(torch.utils.data.Sampler):
    """P firearms x K casings, so hard non-matches (same model, different gun) are in-batch."""

    def __init__(self, rows, p: int, k: int, n_batches: int, seed: int = 0):
        import random

        by: Dict[str, List[int]] = {}
        for i, r in enumerate(rows):
            by.setdefault(r["firearm_id"], []).append(i)
        self.by = {f: v for f, v in by.items() if len(v) >= 2}
        if len(self.by) < p:
            raise ValueError(f"only {len(self.by)} firearms with >=2 casings; need p={p}")
        self.p, self.k, self.n_batches, self.seed = p, k, n_batches, seed

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        import random

        rng = random.Random(self.seed)
        ids = list(self.by)
        for _ in range(self.n_batches):
            batch = []
            for f in rng.sample(ids, self.p):
                pool = self.by[f]
                batch.extend(rng.sample(pool, self.k) if len(pool) >= self.k
                             else rng.choices(pool, k=self.k))
            yield batch
