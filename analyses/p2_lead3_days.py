"""Paper 2: the table of days compared (lead3_days.parquet), one row per province and day forecast 3 days ahead.

Usage: python p2_lead3_days.py ROWS_TIGGE.parquet ZONES OUT.parquet
  ROWS_TIGGE  outputs/forecast/rows_tigge.parquet
  ZONES       outputs/zones with zone_daily.parquet and zone_tiers.parquet
Columns: observed deaths y, expected deaths base (MoMo), excess, an_heat_obs (heat deaths, model), events, probabilities of a
high-mortality day (clim, dlnm_fc, gbm_direct), province maximum tmax (population-weighted mean of the zones) and its P75, P90 and P95 of
May-September 2015-2019, marg90 = tmax - P90, level = deaths forecast without temperature (recent deaths, season, weekday) / expected deaths,
blk = ISO week.
"""
import sys
from pathlib import Path
import pandas as pd

R, Z, OUT = (Path(a) for a in sys.argv[1:4])
f = pd.read_parquet(R); f["date"] = pd.to_datetime(f.date); f["prov"] = f.prov.astype(int); f["excess"] = f.y - f.base; f = f[f.lead == 3]
zd = pd.read_parquet(Z / "zone_daily.parquet", columns=["zone_code", "prov", "date", "tmax"]); zd["date"] = pd.to_datetime(zd.date)
z = zd.merge(pd.read_parquet(Z / "zone_tiers.parquet")[["zone_code", "pop"]], on="zone_code"); z["w"] = z.tmax * z["pop"]
p = z.groupby(["prov", "date"])[["w", "pop"]].sum().reset_index(); p["tmax"] = p.w / p["pop"]
tr = p[(p.date.dt.year <= 2019) & p.date.dt.month.between(5, 9)]; q = tr.groupby("prov").tmax.quantile([.75, .9, .95]).unstack(); q.columns = ["p75", "p90", "p95"]; p = p.merge(q, left_on="prov", right_index=True)
d = f[f.model == "clim"].set_index(["prov", "date"])[["y", "base", "excess", "an_heat_obs", "event_e2op", "event_e3", "mu"]]
d = d.join(f.pivot_table(index=["prov", "date"], columns="model", values="p_e2op")).join(p.set_index(["prov", "date"])[["tmax", "p75", "p90", "p95"]]).reset_index()
d["level"] = d.mu / d.base; d["marg90"] = d.tmax - d.p90; i = d.date.dt.isocalendar(); d["blk"] = i.year.astype(int) * 100 + i.week.astype(int)
d.to_parquet(OUT); print(len(d), "province-days")
