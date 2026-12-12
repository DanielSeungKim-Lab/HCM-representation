# Recomputes every reported value from the DATA files beside this script and exits 1 on any mismatch.
#   python CODE-01-reproduce.py      (numpy, pandas, scipy, statsmodels; no network)

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.meta_analysis import combine_effects

HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda f, **k: pd.read_csv(os.path.join(HERE, f), **k)
OLE, VANISH, SCOUT = "NCT03496168", "NCT01912534", "NCT06253221"      # PIONEER-OLE re-enrolled PIONEER-HCM completers
PUBLISHED = ["NCT04826185", "NCT06081894", "NCT06253221"]      # IMPROVE-HCM, ACACIA-HCM, SCOUT-HCM: race from the primary report
FAILED = []


def check(label, got, reported, dp=0):
    ok = round(float(got), dp) == round(float(reported), dp)
    FAILED.extend([] if ok else [label])
    print(f"{'ok  ' if ok else 'FAIL'} {label:<62s} {got:>9.{dp}f}  reported {reported}")


def pool(d, den="bw"):
    # Random-effects pooled Black share, logit scale, Paule-Mandel between-trial variance;
    # 0.5 continuity correction for zero or full cells.
    x, n = d.black.to_numpy(float), d[den].to_numpy(float)
    add = 0.5 * ((x == 0) | (x == n))
    x, n = x + add, n + 2 * add
    row = combine_effects(np.log(x / (n - x)), 1 / x + 1 / (n - x), method_re="iterated").summary_frame().loc["random effect"]
    inv = lambda z: 100 / (1 + np.exp(-z))
    return inv(row["eff"]), inv(row["ci_low"]), inv(row["ci_upp"])


def share(label, d, reported, den="bw"):
    fit = pool(d, den)
    for name, v, r in zip(("pooled Black share, %", "  95% CI lower", "  95% CI upper"), fit, reported):
        check(f"{label}: {name}" if name[0] != " " else name, v, r, 2)
    return fit


def ppr(label, fit, bench, reported):
    # Pooled share and its interval limits, each divided by the benchmark share.
    for name, v, r in zip((f"{label}: PPR", "  95% CI lower", "  95% CI upper"), (x / bench for x in fit), reported):
        check(name, v, r, 2)


upper = lambda k, n: 100 * (1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k))      # Clopper-Pearson
crude = lambda d, den="bw": 100 * d.black.sum() / d[den].sum()

trials = rd("DATA-01-trials.csv")
counts = rd("DATA-02-race-counts.csv").merge(trials, on="nct", how="left", validate="one_to_one", indicator=True)
assert (counts.pop("_merge") == "both").all(), "race counts for a trial missing from DATA-01"
sites = rd("DATA-03-trial-sites.csv", dtype={"fips": str})
cty = rd("DATA-04-acs-counties.csv", dtype={"fips": str}).set_index("fips")
thr = rd("DATA-05-eligibility-thresholds.csv").set_index("nct")
nh = rd("DATA-06-nhanes-prevalence.csv").set_index(["threshold", "cutoff"])
acs = rd("DATA-07-benchmarks.csv").set_index("population")["count"]
acs_se = rd("DATA-07-benchmarks.csv").set_index("population")["se"]
counts["bw"] = counts.white + counts.black
RACE = ["white", "black", "asian", "aian", "nhpi", "multi", "other", "unknown", "not_permitted"]
assert (counts[RACE].fillna(0) >= 0).all().all(), "negative count"
counts["allrace"] = counts[RACE].sum(axis=1)

# ---- selection. A trial meeting more than one landmark definition takes the lowest-numbered tier met.
landmark = trials[trials.tier.str.startswith("T", na=False)]
lm = counts[counts.nct.isin(landmark.nct)]
race = lm[lm.race_reported]
an = race[race.nct != OLE]                  # analytic set
assert an.nct.is_unique and an.nct.isin(sites.nct).all(), "analytic trial duplicated or without registered US sites"
inc = rd("DATA-08-landmark-trial-inclusion.csv").set_index("nct")
assert set(inc.index) == set(landmark.nct), "inclusion table does not list the 32 landmark trials"
assert set(inc.index[inc.primary_analysis == "Included"]) == set(an.nct), "inclusion table disagrees with the analytic set"
sub = race[~race.nct.isin(PUBLISHED)]       # 13-trial set of the full-length analysis
us_only = lambda d: d[d.geo_class == "US-only"]
check("registered interventional HCM trials", len(trials), 197)
check("landmark trials", len(landmark), 32)
for tier, n in [("T1 label-pivotal", 4), ("T2 sponsor-run registration", 24), ("T3 guideline-cited", 4)]:
    check(f"  {tier}", (landmark.tier == tier).sum(), n)
check("landmark trials with extracted demographics", len(lm), 19)
check("  reporting race", len(race), 16)
check("  reporting no race", (~lm.race_reported).sum(), 3)
check("  race counts from the primary publication", (race.race_source != "registry results").sum(), 4)
check("PIONEER-OLE participants", race.enrolled[race.nct == OLE].iloc[0], 13)
check("analytic trials", len(an), 15)

# ---- national benchmarks, ACS 2019-2023, adults 20+: Black of any ethnicity, non-Hispanic White
B_BW = 100 * acs.black_alone_20plus / (acs.black_alone_20plus + acs.white_nh_20plus)
B_ALL = 100 * acs.black_alone_20plus / acs.all_20plus
check("Black share of Black plus White US adults, %", B_BW, 16.3, 1)
check("Black share of all US adults, %", B_ALL, 12.0, 1)

# ---- primary estimate
check("Black participants", an.black.sum(), 109)
check("Black or White participants", an.bw.sum(), 2281)
check("participants, all race categories", an.allrace.sum(), 2707)
check("participants enrolled", an.enrolled.sum(), 2741)
for t, base, enr in [(VANISH, 178, 211), ("NCT04219826", 95, 96)]:      # VANISH main cohort; REDWOOD-HCM analyzed
    check(f"{t}: baseline population", an.allrace[an.nct == t].iloc[0], base)
    check(f"{t}: enrolled", an.enrolled[an.nct == t].iloc[0], enr)
check("race not reported, analytic trials", an[["unknown", "not_permitted"]].fillna(0).sum().sum(), 127)
for t, k, n in [("NCT04826185", 4, 60), ("NCT06081894", 33, 421), ("NCT06253221", 3, 33)]:      # race from the primary report
    check(f"{t}: Black participants", an.black[an.nct == t].iloc[0], k)
    check(f"{t}: Black or White participants", an.bw[an.nct == t].iloc[0], n)
check("crude Black share, %", crude(an), 4.78, 2)
f_an = share("15 trials", an, (4.58, 3.21, 6.50))
ppr("against Black and White US adults", f_an, B_BW, (0.28, 0.20, 0.40))
check("crude Black share, all races, %", crude(an, "allrace"), 4.03, 2)
ppr("against all US adults", share("all-race denominator", an, (3.99, 2.82, 5.63), "allrace"), B_ALL, (0.33, 0.24, 0.47))

# ---- US-only trials; excluding VANISH (multinational; sites in countries the registry does not list)
u4, nv = us_only(an), an[an.nct != VANISH]
check("US-only trials", len(u4), 4)
check("  Black participants", u4.black.sum(), 11)
check("  Black or White participants", u4.bw.sum(), 302)
check("  crude Black share, %", crude(u4), 3.64, 2)
share("US-only", u4, (3.69, 2.05, 6.53))
check("trials excluding VANISH", len(nv), 14)
check("  Black participants", nv.black.sum(), 106)
check("  Black or White participants", nv.bw.sum(), 2105)
share("excluding VANISH", nv, (4.92, 3.46, 6.95))
ad = an[~an.nct.isin([SCOUT, VANISH])]      # adult-only: SCOUT-HCM (12-17 y) and VANISH (8-45 y) enrolled minors
assert set(inc.index[inc.adult_only_sensitivity == "Included"]) == set(ad.nct), "inclusion table disagrees with the adult-only set"
check("adult-only trials", len(ad), 13)
check("  Black participants", ad.black.sum(), 103)
check("  Black or White participants", ad.bw.sum(), 2072)
ppr("adult-only", share("adult-only", ad, (4.72, 3.27, 6.76)), B_BW, (0.29, 0.20, 0.41))

# ---- US-enrolled participants: the US-only trials and the US sites of VANISH (counts from its investigators)
v = an[an.nct == VANISH].iloc[0]
check("VANISH: enrolled at US sites", v.us_enrolled, 137)
check("VANISH: Black participants at US sites", v.us_black, 3)
check("VANISH: Black share at US sites, %", 100 * v.us_black / v.us_enrolled, 2.2, 1)
ue = pd.concat([u4[["black", "bw"]], pd.DataFrame({"black": [v.us_black], "bw": [v.us_black + v.us_white]})]).astype(float)
check("US-enrolled: trials", len(ue), 5)
check("  Black participants", ue.black.sum(), 14)
check("  Black or White participants", ue.bw.sum(), 439)
ppr("US-enrolled", share("US-enrolled", ue, (3.30, 1.96, 5.49)), B_BW, (0.20, 0.12, 0.34))

# ---- sex, age, enrollment start, race categories
check("female participants", an.female.sum(), 1239)
check("  % of all participants", 100 * an.female.sum() / an.allrace.sum(), 46)
check("trial mean or median age: lowest, years", an.age.min(), 15)
check("  highest", an.age.max(), 60)
check("  VANISH", v.age, 23)
check("  adult-only trials, lowest", ad.age.min(), 47)
check("  adult-only trials, highest", ad.age.max(), 60)
check("earliest registered start, year", int(an.start.min()[:4]), 2010)
check("latest registered start, year", int(an.start.max()[:4]), 2024)
for c, n, k in [("white", 2172, 15), ("asian", 267, 14), ("aian", 4, 11), ("nhpi", 0, 10), ("multi", 0, 9), ("other", 28, 5)]:
    check(f"{c}: participants", an[c].sum(), n)
    check(f"{c}: trials reporting the category", an[c].notna().sum(), k)
check("SEQUOIA-HCM: Asian participants", an.asian[an.acronym == "SEQUOIA-HCM"].iloc[0], 54)

# ---- ceiling on the US-only Black share: every participant recorded as Black assumed US-enrolled;
#      then with participants of unreported race also counted as Black US enrollees. US enrollment is
#      posted by country for four trials and reported in the primary publication for SCOUT-HCM.
cz = an[an.us_enrolled.notna() & (an.nct != VANISH)].set_index("acronym")
nr = cz[["unknown", "not_permitted"]].sum(axis=1)
for t, n_base, n_us, n_black, pct_us, ceiling in [("SEQUOIA-HCM", 282, 94, 3, 33, 3.2), ("MAPLE-HCM", 175, 82, 1, 47, 1.2),
        ("LIBERTY-HCM", 172, 109, 10, 63, 9.2), ("REDWOOD-HCM", 95, 86, 10, 91, 11.6), ("SCOUT-HCM", 44, 29, 3, 66, 10.3)]:
    check(f"{t}: analyzed at baseline", cz.allrace[t], n_base)
    check(f"{t}: enrolled at US sites", cz.us_enrolled[t], n_us)
    check(f"{t}: Black participants", cz.black[t], n_black)
    check(f"{t}: enrolled at US sites, %", 100 * cz.us_enrolled[t] / cz.allrace[t], pct_us)
    check(f"{t}: ceiling, %", 100 * cz.black[t] / cz.us_enrolled[t], ceiling, 1)
check("combined: participants", cz.allrace.sum(), 768)
check("combined: enrolled at US sites", cz.us_enrolled.sum(), 400)
check("combined: enrolled at US sites, %", 100 * cz.us_enrolled.sum() / cz.allrace.sum(), 52)
check("combined: Black participants", cz.black.sum(), 27)
check("combined: ceiling, %", 100 * cz.black.sum() / cz.us_enrolled.sum(), 6.8, 1)
for t, n in [("SCOUT-HCM", 9), ("MAPLE-HCM", 7), ("REDWOOD-HCM", 3), ("LIBERTY-HCM", 2), ("SEQUOIA-HCM", 0)]:
    check(f"{t}: race not reported", nr[t], n)
check("combined: race not reported", nr.sum(), 21)
check("combined: ceiling with unreported race as Black, %", 100 * (cz.black.sum() + nr.sum()) / cz.us_enrolled.sum(), 12.0, 1)
for t, pct in [("REDWOOD-HCM", 15.1), ("SCOUT-HCM", 41.4)]:
    check(f"{t}: ceiling with unreported race as Black, %", 100 * (cz.black + nr)[t] / cz.us_enrolled[t], pct, 1)
ca, nra = cz.drop("SCOUT-HCM"), nr.drop("SCOUT-HCM")
check("four adult trials: Black participants", ca.black.sum(), 24)
check("four adult trials: enrolled at US sites", ca.us_enrolled.sum(), 371)
check("four adult trials: ceiling, %", 100 * ca.black.sum() / ca.us_enrolled.sum(), 6.5, 1)
check("four adult trials: ceiling with unreported race as Black, %", 100 * (ca.black.sum() + nra.sum()) / ca.us_enrolled.sum(), 9.7, 1)
# six trials: adding VANISH, whose US participants all had race recorded
check("VANISH: US participants with unreported race", v.us_enrolled - v.us_white - v.us_black, 0)
k6, n6 = cz.black.sum() + v.us_black, cz.us_enrolled.sum() + v.us_enrolled
check("six trials: Black participants", k6, 30)
check("six trials: enrolled at US sites", n6, 537)
check("six trials: ceiling, %", 100 * k6 / n6, 5.6, 1)
check("six trials: Black participants plus all with unreported race", k6 + nr.sum(), 51)
check("six trials: ceiling with unreported race as Black, %", 100 * (k6 + nr.sum()) / n6, 9.5, 1)

# ---- Hispanic sensitivity: all reported Hispanic participants assigned to White and removed;
#      trials not reporting ethnicity unchanged
h = an.assign(bw=an.black + np.maximum(an.white - an.hispanic.fillna(0), 0))
check("Black PPR, Hispanic participants removed from White", pool(h)[0] / B_BW, 0.30, 2)

# ---- site-county benchmark: mean county share over registered US site records (each site once).
#      First on all ages (non-Hispanic Black and White), then on the national definition, which is the one reported.
cshare = 100 * cty.black_nh / (cty.black_nh + cty.white_nh)
by_site = lambda fips: cshare[list(fips)].mean()
us = sites[sites.nct.isin(an.nct)]
hosts = cty.loc[sorted(set(us.fips))]
catch = by_site(us.fips)
check("US site records", len(us), 381)
check("host counties", len(hosts), 77)
check("US Black residents living in a host county, %", 100 * hosts.black_nh.sum() / cty.black_nh.sum(), 36.2, 1)
check("US White residents living in a host county, %", 100 * hosts.white_nh.sum() / cty.white_nh.sum(), 21.0, 1)
check("site-county benchmark, %", catch, 26.2, 1)
check("  PPR", f_an[0] / catch, 0.17, 2)
check("  gap from the pooled share, points", catch - f_an[0], 21.7, 1)
# same benchmark on the national definition: adults 20+, Black of any ethnicity, non-Hispanic White
ashare = 100 * cty.black_any_20plus / (cty.black_any_20plus + cty.white_nh_20plus)
by_site_adult = lambda fips: ashare[list(fips)].mean()
check("site-county benchmark, adults 20+, %", by_site_adult(us.fips), 24.9, 1)
rows_a = [(100 * r.black / r.bw, upper(r.black, r.bw), by_site_adult(sites.fips[sites.nct == r.nct])) for r in an.itertuples()]
check("  trials below their own adult benchmark", sum(o < e for o, _, e in rows_a), 15)
check("  upper 95% limit also below", sum(u < e for _, u, e in rows_a), 15)
catch_a = by_site_adult(us.fips)
ppr("against the site-county benchmark, adults 20+", f_an, catch_a, (0.18, 0.13, 0.26))
check("  gap from the pooled share, points", catch_a - f_an[0], 20.3, 1)
check("    95% CI lower", catch_a - f_an[2], 18.4, 1)
check("    95% CI upper", catch_a - f_an[1], 21.7, 1)
check("US Black adults living in a host county, %", 100 * hosts.black_any_20plus.sum() / cty.black_any_20plus.sum(), 36.1, 1)
check("US White adults living in a host county, %", 100 * hosts.white_nh_20plus.sum() / cty.white_nh_20plus.sum(), 21.5, 1)

# ---- ACS sampling error in the benchmarks: standard errors from the published margins of error,
#      delta method for each share, counties independent; intervals above treat the benchmarks as fixed
share_se = lambda b, sb, w, sw: 100 * np.sqrt((w * sb) ** 2 + (b * sw) ** 2) / (b + w) ** 2
wts = us.fips.value_counts() / len(us)
c = cty.loc[wts.index]
se_cty = np.sqrt(((wts * share_se(c.black_any_20plus, c.black_any_20plus_se, c.white_nh_20plus, c.white_nh_20plus_se)) ** 2).sum())
se_nat = share_se(acs.black_alone_20plus, acs_se.black_alone_20plus, acs.white_nh_20plus, acs_se.white_nh_20plus)
se_log = (np.log(f_an[2]) - np.log(f_an[1])) / 3.92
for label, b, sb, ci, r in [("national", B_BW, se_nat, (16.29, 16.32), (0.28, 0.20, 0.40)), ("site-county", catch_a, se_cty, (24.83, 24.92), (0.18, 0.13, 0.26))]:
    check(f"{label} benchmark: 95% CI lower, %", b - 1.96 * sb, ci[0], 2)
    check("  95% CI upper, %", b + 1.96 * sb, ci[1], 2)
    sl = np.sqrt(se_log ** 2 + (sb / b) ** 2)
    ppr(f"{label}, with benchmark error", [f_an[0] * np.exp(z * sl) for z in (0, -1.96, 1.96)], b, r)
    check("  benchmark share of the variance of the ratio below 0.1%", (sb / b) ** 2 / sl ** 2 < 0.001, 1)
check("gap with benchmark error: 95% CI lower, points", catch_a - f_an[0] - np.hypot(1.96 * se_cty, f_an[2] - f_an[0]), 18.4, 1)
check("  95% CI upper", catch_a - f_an[0] + np.hypot(1.96 * se_cty, f_an[0] - f_an[1]), 21.7, 1)


def below(d):
    # trials whose observed share, and whose upper 95% limit, fall below their own benchmark
    rows = [(100 * r.black / r.bw, upper(r.black, r.bw), by_site(sites.fips[sites.nct == r.nct])) for r in d.itertuples()]
    return sum(o < e for o, _, e in rows), sum(u < e for _, u, e in rows)


check("trials below their own benchmark", below(an)[0], 15)
check("  upper 95% limit also below", below(an)[1], 15)
check("full-length set: trials below their own benchmark", below(sub)[0], 13)

# ---- eligibility thresholds: aggregate illustration. NHANES exclusion rates at each analytic trial's
#      own cutoff, weighted by the share of analytic participants in trials using it, applied in sequence.
for col, cut, n in [("bmi_max", 35, 5), ("bmi_max", 37, 1), ("bmi_max", 40, 1), ("ntprobnp_min_pg_ml", 300, 3),
                    ("ntprobnp_min_black_pg_ml", 225, 2), ("hemoglobin_min_g_dl", 10, 2), ("egfr_min", 30, 1)]:
    check(f"landmark trials with {col} = {cut}", (thr[col] == cut).sum(), n)
for (col, cut), pts in {("bmi_max", 35): 8.3, ("hemoglobin_min_g_dl", 10): 2.3, ("egfr_min", 30): 1.3,
                        ("ntprobnp_min_pg_ml", 300): 5.4}.items():
    check(f"excess Black exclusion, {col} = {cut:g}, points", nh.black_nh_pct[col, cut] - nh.white_nh_pct[col, cut], pts, 1)
check("excess Black exclusion, floor of 225 for Black and 300 for other participants, points",
      nh.black_nh_pct["ntprobnp_min_pg_ml", 225] - nh.white_nh_pct["ntprobnp_min_pg_ml", 300], 3.0, 1)
thr["black_floor"] = thr.ntprobnp_min_black_pg_ml.fillna(thr.ntprobnp_min_pg_ml)      # cutoff applied to Black participants
used, bw = thr[thr.index.isin(an.nct)], an.set_index("nct").bw


def closed(start, skip=()):
    # percent of the gap between a county benchmark and the pooled share that the thresholds account for
    e = start
    for col, bcol in [("bmi_max", "bmi_max"), ("hemoglobin_min_g_dl", "hemoglobin_min_g_dl"), ("egfr_min", "egfr_min"), ("ntprobnp_min_pg_ml", "black_floor")]:
        for (cut, bcut), g in used[used[col].notna() & (col not in skip)].groupby([col, bcol]):
            cov = bw[g.index].sum() / bw.sum()
            b, w, q = nh.black_nh_pct[col, bcut] / 100 * cov, nh.white_nh_pct[col, cut] / 100 * cov, e / 100
            e = 100 * q * (1 - b) / (q * (1 - b) + (1 - q) * (1 - w))
    return 100 * (start - e) / (start - f_an[0])


check("analytic trials using a renal threshold", used.egfr_min.notna().sum(), 0)
for col, pct in [("bmi_max", 35), ("ntprobnp_min_pg_ml", 22), ("hemoglobin_min_g_dl", 16)]:
    check(f"analytic participants in trials using {col}, %", 100 * bw[used.index[used[col].notna()]].sum() / bw.sum(), pct)
check("share of the gap closed by the thresholds, %", closed(catch_a), 3.3, 1)
check("  without the NT-proBNP floor, %", closed(catch_a, skip=("ntprobnp_min_pg_ml",)), 2.5, 1)
check("  all-ages county definition, %", closed(catch), 3.2, 1)

# ---- 13-trial set of the full-length analysis (includes the open-label extension), and that set without the extension
check("full-length set: Black participants", sub.black.sum(), 70)
check("full-length set: Black or White participants", sub.bw.sum(), 1780)
check("full-length set: crude Black share, %", crude(sub), 3.93, 2)
f_sub = share("full-length set", sub, (3.98, 2.68, 5.86))
ppr("full-length set", f_sub, B_BW, (0.24, 0.16, 0.36))
check("full-length set: PPR against the site-county benchmark", f_sub[0] / by_site(sites.fips[sites.nct.isin(sub.nct)]), 0.15, 2)
mid = sub[sub.nct != OLE]
check("without the extension: Black participants", mid.black.sum(), 69)
check("without the extension: Black or White participants", mid.bw.sum(), 1767)
check("without the extension: crude Black share, %", crude(mid), 3.90, 2)
ppr("without the extension", share("without the extension", mid, (3.85, 2.54, 5.79)), B_BW, (0.24, 0.16, 0.35))
check("without the extension: PPR against the site-county benchmark", pool(mid)[0] / by_site(sites.fips[sites.nct.isin(mid.nct)]), 0.15, 2)
for label, d, k, reported in [("full-length set, US-only landmark", us_only(sub), 5, (3.92, 2.24, 6.77)),
                              ("full-length set, US-only, any tier", us_only(counts[counts.race_reported & ~counts.nct.isin(PUBLISHED)]), 7, (6.51, 3.82, 10.89)),
                              ("full-length set, multinational landmark", sub[sub.geo_class != "US-only"], 8, (3.58, 1.91, 6.61))]:
    check(f"{label}: trials", len(d), k)
    share(label, d, reported)

print(f"\n{'all values reproduce' if not FAILED else 'MISMATCH: ' + '; '.join(FAILED)}")
sys.exit(1 if FAILED else 0)
