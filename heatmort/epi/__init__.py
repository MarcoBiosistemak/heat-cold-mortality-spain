"""Epidemiological layer: who is at risk, where, from which exposures, and how regions resemble each other.

descriptives  — Table 1 by province and autonomous community (mortality, population/age, climate, pollution,
                settlement pattern)
associations  — exposure–mortality associations of every environmental feature, per province, pooled per
                autonomous community and nationally (random-effects meta-analysis)
risk          — risk indicators from the two-stage DLNM (RR at P99/P1 vs MMT, MMT, attributable fractions) by
                province, autonomous community, sex and age group
similarity    — clusters of provinces and autonomous communities with similar risk profiles (with stability)
modifiers     — effect modification: which province characteristics (climate, age structure, urbanisation,
                health-system indicators) explain why heat/cold risk differs (meta-regression)
health_system — the health-system lens: burden vs capacity, coverage of the official heat-alert thresholds,
                peer groups of autonomous communities
"""
