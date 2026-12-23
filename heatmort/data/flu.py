"""Weekly influenza activity in Spain (WHO FluNet), as a daily covariate for the cold-burden sensitivity analysis.

FluNet reports, per country and ISO week, the specimens processed and the specimens positive for influenza. We use the
share positive (national; FluNet has no regional breakdown), assign it to the 7 days of its week and average it over the
current and previous 13 days (influenza deaths follow infection by one to two weeks).

Source: WHO FluNet public API (no key). If the download fails, save the FluNet export for Spain by hand (WHO FluNet
web page -> download CSV) to inputs/flunet_spain.csv and rerun.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import get_logger, http_download

log = get_logger("flu")
URLS = ["https://xmart-api-public.who.int/FLUMART/VIW_FNT?$format=csv&$filter=COUNTRY_CODE%20eq%20%27ESP%27",
        "https://xmart-api-public.who.int/FLUMART/VIW_FNT?$format=csv&$filter=ISO3%20eq%20%27ESP%27"]


def _pick(cols, names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def weekly(cfg) -> pd.DataFrame:
    local = Path(str(cfg.get_path("flu.file", "inputs/flunet_spain.csv")))
    raw = Path(cfg.path("raw")) / "flu" / "flunet_esp.csv"
    src = None
    if local.exists():
        src = local
    else:
        for u in [str(cfg.get_path("flu.url", ""))] * bool(cfg.get_path("flu.url", "")) + URLS:
            try:
                http_download(u, raw, min_bytes=1000, retries=2, wait=10)
                src = raw
                break
            except Exception as e:  # noqa: BLE001
                log.warning("FluNet download failed (%s): %s", u[:60], e)
    if src is None:
        raise RuntimeError("no FluNet data: save the FluNet CSV for Spain to inputs/flunet_spain.csv")
    d = pd.read_csv(src, low_memory=False)
    cc = _pick(d.columns, ["COUNTRY_CODE", "ISO3", "COUNTRY_AREA_TERRITORY", "Country"])
    if cc is not None:
        d = d[d[cc].astype(str).str.upper().isin(["ESP", "SPAIN"])]
    dc = _pick(d.columns, ["ISO_WEEKSTARTDATE", "ISO_SDATE", "SDATE", "Start date"])
    pc = _pick(d.columns, ["INF_ALL", "ALL_INF", "Total number of influenza positive viruses"])
    nc = _pick(d.columns, ["SPEC_PROCESSED_NB", "Specimen processed", "SPEC_RECEIVED_NB"])
    if dc is None or pc is None:
        raise RuntimeError(f"FluNet file without date/positives columns: {list(d.columns)[:20]}")
    w = pd.DataFrame({"week_start": pd.to_datetime(d[dc], errors="coerce").dt.normalize(),
                      "pos": pd.to_numeric(d[pc], errors="coerce"),
                      "n": pd.to_numeric(d[nc], errors="coerce") if nc else np.nan})
    w = w.dropna(subset=["week_start"]).groupby("week_start", as_index=False)[["pos", "n"]].sum(min_count=1)
    w["positivity"] = np.where(w["n"] >= 10, w["pos"] / w["n"], np.nan)
    log.info("FluNet Spain: %d weeks %s to %s; positivity available in %d", len(w), w["week_start"].min().date(),
             w["week_start"].max().date(), int(w["positivity"].notna().sum()))
    return w


def daily(cfg) -> pd.DataFrame:
    """date, flu: share of specimens positive, mean of days t-13..t (log counts where positivity is missing)."""
    w = weekly(cfg)
    days = pd.date_range(w["week_start"].min(), w["week_start"].max() + pd.Timedelta(days=6))
    s = pd.Series(np.nan, index=days)
    use_pos = w["positivity"].notna().mean() > 0.8
    val = w["positivity"] if use_pos else np.log1p(w["pos"])
    for ws, v in zip(w["week_start"], val):
        s.loc[ws:ws + pd.Timedelta(days=6)] = v
    s = s.rolling(14, min_periods=7).mean()
    return pd.DataFrame({"date": s.index, "flu": s.to_numpy()})
