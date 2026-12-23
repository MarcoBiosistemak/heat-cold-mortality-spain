"""National + regional (autonomous community) public holidays per province, from python-holidays."""
from __future__ import annotations

import pandas as pd

from .. import provinces as P


def table(provs: list[int], years: list[int]) -> pd.DataFrame:
    import holidays

    import os

    country = os.environ.get("HEATMORT_COUNTRY", "ES")      # another country's holidays (docs/ADAPTING.md)
    tab = P.table().set_index("ine_code")
    nat = holidays.country_holidays(country, years=years)
    rows = []
    for prov in provs:
        sub = str(tab.loc[prov, "ccaa"])
        try:
            reg = holidays.country_holidays(country, subdiv=sub, years=years)
        except (NotImplementedError, KeyError):
            reg = nat
        for d, name in reg.items():
            rows.append((prov, pd.Timestamp(d), d in nat, name))
    df = pd.DataFrame(rows, columns=["prov", "date", "national", "holiday_name"])
    return df.drop_duplicates(["prov", "date"]).reset_index(drop=True)
