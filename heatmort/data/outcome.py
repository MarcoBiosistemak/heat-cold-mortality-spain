"""Optional alternative health outcome (instead of MoMo all-cause deaths): any daily count by province, e.g.
hospital admissions from the CMBD (Ministerio de Sanidad, on request), Osakidetza admissions or emergency visits
(data agreement), or cause-specific deaths if a daily file becomes available.

Set in the config (keep the outputs of each outcome apart):
    outcome:
      file: /scratch/<user>/outcomes/osakidetza_admissions.csv     # CSV or parquet
      name: hospital admissions (all causes)
    paths: {panel: ${data_root}/panel_admissions, outputs: ${data_root}/outputs_admissions}

File layout (one row per province, day and stratum; strata are optional):
    date        YYYY-MM-DD
    prov        INE province code (1..52) or name (e.g. Bizkaia)
    sex         all | M | F            (optional; default all; H/hombre/V = M, mujer = F)
    age         all | 0-14 | 15-44 | 45-64 | 65-74 | 75-84 | +85   (optional; default all; MoMo's disjoint groups)
    count       number of events
Every analysis then runs unchanged on that outcome (only provinces and days present in the file are used).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import provinces as P
from ..utils import get_logger

log = get_logger("outcome")
AGES = ["all", "0-14", "15-44", "45-64", "65-74", "75-84", "+85"]


def configured(cfg) -> bool:
    return bool(cfg.get_path("outcome.file", None))


def _sex(v) -> str | None:
    s = P.strip_accents(str(v)).strip().lower()
    if s in ("all", "t", "total", "ambos", "ambos sexos", "both", "nan", ""):
        return "all"
    if s in ("m", "h", "v", "male", "men", "hombre", "hombres", "varon", "varones"):
        return "M"
    if s in ("f", "female", "women", "mujer", "mujeres"):
        return "F"
    return None


def _age(v) -> str | None:
    s = str(v).strip().lower().replace(" ", "")
    if s in ("all", "total", "todas", "todos", "nan", ""):
        return "all"
    s = {"85+": "+85", ">=85": "+85", "85ymas": "+85", "0-14": "0-14"}.get(s, s)
    return s if s in AGES else None


def load(cfg) -> pd.DataFrame | None:
    """The outcome file in the deaths_province layout (date, prov, sex, age, obs, provisional), or None."""
    f = cfg.get_path("outcome.file", None)
    if not f:
        return None
    from ..config import PROJECT_ROOT

    p = Path(f)
    p = p if p.is_absolute() else PROJECT_ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"outcome.file {p} not found")
    d = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, sep=None, engine="python")
    d.columns = [c.strip().lower() for c in d.columns]
    if not {"date", "prov", "count"} <= set(d.columns):
        raise ValueError(f"{p.name}: needs columns date, prov, count (optional sex, age); has {list(d.columns)}")
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d["prov"] = d["prov"].map(lambda v: P.resolve(v))
    d["sex"] = d["sex"].map(_sex) if "sex" in d else "all"
    d["age"] = d["age"].map(_age) if "age" in d else "all"
    d["obs"] = pd.to_numeric(d["count"], errors="coerce")
    bad = d["date"].isna() | d["prov"].isna() | d["sex"].isna() | d["age"].isna()
    if bad.any():
        log.warning("%s: %d rows with unreadable date/province/sex/age dropped (e.g. %s)", p.name, int(bad.sum()),
                    d.loc[bad].head(3).to_dict("records"))
    d = d[~bad].copy()
    d["prov"] = d["prov"].astype(int)
    d = d.groupby(["date", "prov", "sex", "age"], as_index=False)["obs"].sum()
    if not (d["sex"] == "all").any():                                     # sex-specific only: add the total
        d = pd.concat([d, d.groupby(["date", "prov", "age"], as_index=False)["obs"].sum().assign(sex="all")], ignore_index=True)
    # complete the calendar inside each province's coverage: missing days = 0 events
    out = []
    for (pv, sx, ag), g in d.groupby(["prov", "sex", "age"]):
        idx = pd.date_range(g["date"].min(), g["date"].max(), freq="D")
        out.append(g.set_index("date")["obs"].reindex(idx, fill_value=0.0).rename_axis("date").reset_index()
                   .assign(prov=pv, sex=sx, age=ag))
    d = pd.concat(out, ignore_index=True)
    for c in ("base", "momo_heat", "momo_cold"):
        d[c] = np.nan
    d["base_q01"], d["base_q99"] = 0, 0
    d["provisional"] = False
    log.info("outcome '%s' from %s: %d provinces, %s..%s, %.0f events", cfg.get_path("outcome.name", "custom"), p.name,
             d["prov"].nunique(), d["date"].min().date(), d["date"].max().date(), d.loc[(d["sex"] == "all") & (d["age"] == "all"), "obs"].sum())
    return d
