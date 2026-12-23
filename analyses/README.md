# Scripts behind the papers

They read the outputs of the pipeline and print or draw results of the papers. Each file starts with its usage.
The figures of the main texts do not need them: see `../papers/`.

Some supplementary figures were drawn interactively; their numbers are in the pipeline outputs, but no script for them is included.

| Script | Paper | What it gives |
|---|---|---|
| `p1_optimum.py` | 1 | heat and cold deaths against a common optimum percentile; province optimum intervals; burden with the optimum located again in every draw |
| `p1_extra_sims.py` | 1 | three further known-truth scenarios for the DLNM |
| `figures_optimum.py`, `style.py` | 1 | figure of the optimum |
| `p2_lead3_days.py` | 2 | the table of province-days compared (forecasts issued 3 days ahead) |
| `p2_weekday.py` | 2 | **main comparison**, with the day of the week matched: deaths per alert day, other ways of rebuilding alerts, hot days, a rule fixed in advance, calibration |
| `p2_weekday_tables.py` | 2 | its tables, and the data of figures 1, 3 and 4 |
| `p2_extra_analyses.py` | 2 | first version of the comparison (day of the week not matched) and forecast skill |
| `p2_episodes_stations.py` | 2 | heat-wave table, station rules and heat-wave AUCs |
| `p2_tables_figures.py` | 2 | tables and figures on thresholds, rules and forecast skill. Its tables `p2_forecast`, `p2_split`, `p2_hotdays` and its figure `fig_p2_decisions` belong to the first version and are not in the paper |
