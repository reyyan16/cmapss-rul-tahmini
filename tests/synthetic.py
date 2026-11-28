"""Test amaçlı, C-MAPSS dosya biçiminde SAHTE veri üretir (gerçek veri yerine geçmez)."""
from pathlib import Path

import numpy as np

COND_POINTS = np.array([[0, 0, 100], [10, 0.25, 100], [20, 0.7, 100],
                        [25, 0.62, 60], [35, 0.84, 100], [42, 0.84, 100]], dtype=float)
CONSTANT = {1, 5, 10, 16, 18, 19}


def _engine(rng, life, n_cond):
    t = np.arange(1, life + 1)
    cond = rng.integers(0, n_cond, size=life) if n_cond > 1 else np.zeros(life, int)
    ops = COND_POINTS[cond] if n_cond > 1 else np.tile([0.0, 0.0, 100.0], (life, 1))
    ops = ops + rng.normal(0, [0.002, 0.0002, 0], size=ops.shape)
    deg = np.exp(4 * (t / life)) / np.exp(4)
    sensors = []
    for i in range(1, 22):
        base = 100.0 + 10 * i + (cond * (5 + i) if n_cond > 1 else np.zeros(life))
        if i in CONSTANT:
            sensors.append(base.astype(float))
        elif i == 6:
            sensors.append(base + rng.choice([0.0, 0.01], size=life, p=[0.97, 0.03]))
        else:
            sign = 1 if i % 2 else -1
            sensors.append(base + sign * 2.0 * deg + rng.normal(0, 0.3, life))
    return t, ops, np.column_stack(sensors)


def write_fake_dataset(raw_dir: Path, name: str, n_units: int, n_cond: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows_tr, rows_te, rul = [], [], []
    for u in range(1, n_units + 1):
        life = int(rng.integers(128, 360))
        t, ops, s = _engine(rng, life, n_cond)
        rows_tr.append(np.column_stack([np.full(life, u), t, ops, s]))
        life2 = int(rng.integers(128, 360))
        t2, ops2, s2 = _engine(rng, life2, n_cond)
        cut = int(rng.integers(20, life2 - 5))  # kısa test motorları da oluşsun
        rows_te.append(np.column_stack([np.full(cut, u), t2[:cut], ops2[:cut], s2[:cut]]))
        rul.append(life2 - cut)

    def dump(path, arr):
        with open(path, "w") as f:
            for r in arr:
                f.write(f"{int(r[0])} {int(r[1])} " + " ".join(f"{v:.4f}" for v in r[2:]) + " \n")

    dump(raw_dir / f"train_{name}.txt", np.vstack(rows_tr))
    dump(raw_dir / f"test_{name}.txt", np.vstack(rows_te))
    (raw_dir / f"RUL_{name}.txt").write_text("".join(f"{r} \n" for r in rul))
