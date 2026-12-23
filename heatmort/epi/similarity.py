"""Which provinces and autonomous communities look alike? Clusters of temperature–mortality risk profiles.

Profile of a province (all ages): log RR vs the MMT at the temperature percentiles 1, 2.5, 5, 10, 25, 75, 90,
95, 97.5, 99 (the shape of its BLUP curve on its own climate's scale), the MMT percentile, and the heat and
cold attributable fractions. A second, "context" profile adds climate and population features (mean and IQR
of temperature, share 80+, urban share). Features are standardised; Ward hierarchical clustering; the
number of clusters k maximises the silhouette (2..8). Stability: the clustering is repeated on Monte Carlo
draws of the BLUP coefficients (the profile's uncertainty) and the co-assignment frequency of every pair of
provinces is reported; each province's stability = mean co-assignment with the members of its cluster.
Autonomous communities: population-weighted means of their provinces' profiles, distance matrix and clusters
(peer groups that face a similar risk profile).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import provinces as P
from ..utils import get_logger
from . import risk

log = get_logger("epi.similarity")
PROFILE_PCTS = [1, 2.5, 5, 10, 25, 75, 90, 95, 97.5, 99]


def _profile_from_coef(r, coef) -> np.ndarray:
    pc = np.asarray(r["pcts"], float)
    x = np.interp(PROFILE_PCTS, np.arange(101), pc)
    grid = np.interp(np.arange(1, 100), np.arange(101), pc)
    lpg = risk.log_rr(r, grid, coef=coef, cen=pc[50])
    i0 = int(np.argmin(lpg))
    lp = risk.log_rr(r, x, coef=coef, cen=float(grid[i0]))
    return np.concatenate([lp, [float(i0 + 1)]])


def profiles(cfg, subgroup: str = "all", n_draws: int = 100, seed: int = 3):
    b = risk.load_blup(cfg)
    if b is None:
        return None, None, None
    b = b[b["subgroup"] == subgroup].reset_index(drop=True)
    ind = risk.indicators(cfg)
    rng = np.random.default_rng(seed)
    names = [f"lrr_p{p:g}" for p in PROFILE_PCTS] + ["mmt_pct"]
    base, draws = [], []
    for _, r in b.iterrows():
        base.append(_profile_from_coef(r, r["blup"]))
        k = len(r["blup"])
        D = rng.multivariate_normal(r["blup"], np.asarray(r["blup_vcov"]).reshape(k, k), size=n_draws, method="svd")
        draws.append(np.array([_profile_from_coef(r, d) for d in D]))
    X = pd.DataFrame(base, columns=names)
    X.insert(0, "prov", b["prov"].to_numpy())
    Xd = np.stack(draws, axis=1)                  # (n_draws, n_prov, n_feat)
    if ind is not None:
        a = ind[ind["subgroup"] == subgroup].set_index("prov")
        for c in ("af_heat", "af_cold"):
            if c in a:
                X[c] = X["prov"].map(a[c])
    return X, Xd, names


def _standardise(A: np.ndarray, mu=None, sd=None):
    mu = np.nanmean(A, axis=0) if mu is None else mu
    sd = np.nanstd(A, axis=0) if sd is None else sd
    sd = np.where(sd > 0, sd, 1.0)
    return np.nan_to_num((A - mu) / sd), mu, sd


def cluster(Z: np.ndarray, kmax: int = 8) -> tuple[np.ndarray, int, float]:
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.metrics import silhouette_score

    n = len(Z)
    if n < 4:
        return np.ones(n, dtype=int), 1, np.nan
    L = linkage(Z, method="ward")
    best = (2, -1.0, fcluster(L, 2, "maxclust"))
    for k in range(2, min(kmax, n - 1) + 1):
        lab = fcluster(L, k, "maxclust")
        if len(np.unique(lab)) < 2:
            continue
        s = silhouette_score(Z, lab)
        if s > best[1]:
            best = (k, s, lab)
    return best[2], best[0], float(best[1])


def run(cfg, subgroup: str = "all") -> dict[str, pd.DataFrame]:
    from scipy.cluster.hierarchy import fcluster, linkage

    X, Xd, names = profiles(cfg, subgroup, n_draws=int(cfg.get_path("epi.cluster_draws", 100)))
    kmax = int(cfg.get_path("epi.kmax", 8))
    if X is None or len(X) < 4:
        return {}
    feats = names + [c for c in ("af_heat", "af_cold") if c in X]
    Z, mu, sd = _standardise(X[feats].to_numpy(float))
    lab, k, sil = cluster(Z, kmax=kmax)
    # stability over MC draws of the curve profile (AFs fixed at their point values)
    n = len(X)
    co = np.zeros((n, n))
    nd = Xd.shape[0]
    extra = X[[c for c in ("af_heat", "af_cold") if c in X]].to_numpy(float)
    for d in range(nd):
        A = np.column_stack([Xd[d], extra]) if extra.size else Xd[d]
        Zd, _, _ = _standardise(A, mu, sd)
        ld = fcluster(linkage(Zd, method="ward"), k, "maxclust")
        co += (ld[:, None] == ld[None, :])
    co /= nd
    stab = np.array([co[i, lab == lab[i]].mean() for i in range(n)])
    out = X.assign(cluster=lab, stability=stab, k=k, silhouette=sil, ccaa=X["prov"].map(P.ccaa_map()),
                   province=X["prov"].map(P.name), subgroup=subgroup)
    prof = out.groupby("cluster")[feats].mean().reset_index()
    prof["n_prov"] = out.groupby("cluster").size().to_numpy()
    prof["members"] = out.groupby("cluster")["province"].apply(lambda s: ", ".join(s)).to_numpy()
    coassign = pd.DataFrame(co, index=pd.Index(X["prov"], name="prov_a"), columns=pd.Index(X["prov"], name="prov_b")).stack().rename("co_assignment").reset_index()
    # context profile (risk + climate + population)
    from . import descriptives

    tables = {"clusters_province": out, "cluster_profiles": prof, "cluster_coassignment": coassign}
    try:
        desc = descriptives.province_table(cfg)
        ctx_cols = [c for c in ("tmean", "tmean_p99", "tmean_p1", "share80", "urban_share") if c in desc]
        C = out.merge(desc[["prov"] + ctx_cols], on="prov", how="left")
        Zc, _, _ = _standardise(C[feats + ctx_cols].to_numpy(float))
        labc, kc, silc = cluster(Zc, kmax=kmax)
        tables["clusters_province"]["cluster_context"] = labc
        # autonomous communities: population-weighted mean profiles
        pop = desc.set_index("prov")["pop"]
        C["w"] = C["prov"].map(pop).fillna(1.0)
        cols = feats + ctx_cols
        cc = C.groupby("ccaa").apply(lambda g: pd.Series({c: np.average(g[c].astype(float), weights=g["w"]) for c in cols}),
                                     include_groups=False)
        Zcc, _, _ = _standardise(cc.to_numpy(float))
        labcc, kcc, silcc = cluster(Zcc, kmax=6)
        dist = np.sqrt(((Zcc[:, None, :] - Zcc[None, :, :]) ** 2).sum(-1))
        tables["clusters_ccaa"] = cc.reset_index().assign(cluster=labcc, k=kcc, silhouette=silcc,
                                                         ccaa_name=lambda d: d["ccaa"].map(P.CCAA_NAMES))
        tables["ccaa_distance"] = pd.DataFrame(dist, index=pd.Index(cc.index, name="ccaa_a"),
                                               columns=pd.Index(cc.index, name="ccaa_b")).stack().rename("distance").reset_index()
    except Exception as e:  # noqa: BLE001
        log.warning("context/CCAA clustering skipped: %s", e)
    return tables
