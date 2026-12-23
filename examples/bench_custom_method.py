"""Score your own attribution method against the two-stage DLNM on data with a KNOWN burden.

    python examples/bench_custom_method.py --config configs/default.yaml        # real panel (after the DLNM ran)
    python examples/bench_custom_method.py --synthetic --data-root /tmp/hm_demo  # synthetic demo region

The example method is a deliberately simple one (a province Poisson GLM with a linear term above and below the
median temperature); replace ``my_method`` with yours. It must return, per unit ('ES' for the total), the heat and
cold attributable deaths with optional 95% limits.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from heatmort import config
from heatmort.bench import KnownTruthBenchmark, dlnm_method
from heatmort.models import glm


def my_method(df: pd.DataFrame) -> pd.DataFrame:
    rows, tot = [], {"heat": 0.0, "cold": 0.0}
    for p, g in df[df["use"]].groupby("prov"):
        x = g["tmean"].to_numpy(float)
        y = g["deaths"].to_numpy(float)
        c = np.median(x)
        doy = 2 * np.pi * g["doy"].to_numpy(float) / 365.25
        X = np.column_stack([np.ones(len(g)), np.clip(x - c, 0, None), np.clip(c - x, 0, None), np.sin(doy), np.cos(doy)])
        f = glm.fit_quasipoisson(X, y)
        mu = f.predict(X)
        for comp, j in (("heat", 1), ("cold", 2)):
            Xc = X.copy()
            Xc[:, j] = 0
            an = float(np.sum(mu - f.predict(Xc)))
            rows.append({"prov": str(p), "period": "all", "component": comp, "est": an, "lo": np.nan, "hi": np.nan,
                         "perspective": "back"})
            tot[comp] += an
    rows += [{"prov": "ES", "period": "all", "component": k, "est": v, "lo": np.nan, "hi": np.nan, "perspective": "back"}
             for k, v in tot.items()]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--data-root")
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    cfg = config.load(a.config, synthetic=a.synthetic, data_root=a.data_root)
    if a.synthetic:
        from heatmort import folds, synthetic
        from heatmort.models import dlnm as D

        synthetic.make_quick(cfg)
        folds.write(cfg)
        D.run(cfg, stage="subgroups", engine="python")
    bench = KnownTruthBenchmark(cfg)
    res = bench.run({"dlnm": dlnm_method(cfg), "my_method": my_method}, scenarios=["dlnm_truth", "hockey_stick"],
                    reps=range(a.reps))
    s = bench.summary(res)
    print(s[s["level"] == "national"][["scenario", "method", "component", "n", "rel_bias", "coverage"]].to_string(index=False))


if __name__ == "__main__":
    main()
