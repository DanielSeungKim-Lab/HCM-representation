Black representation in landmark hypertrophic cardiomyopathy trials
Replication files

Run:  python CODE-01-reproduce.py
      Needs numpy, pandas, scipy, statsmodels; no network. Recomputes every reported value
      and exits 1 on any mismatch.

CODE-01-reproduce.py                all analyses

DATA-01-trials.csv                  197 registered interventional HCM trials: landmark tier,
                                    enrollment geography

DATA-02-race-counts.csv             race and ethnicity counts of the baseline population, 26 trials;
                                    US enrollment where reported; sex, mean or median age and registered
                                    start date of the 15 analytic trials

DATA-03-trial-sites.csv             registered US sites of the 16 race-reporting landmark trials,
                                    with county FIPS (381 sites of the analytic trials, in 77 counties)

DATA-04-acs-counties.csv            ACS 2019-2023 table B03002 by county, all ages:
                                    non-Hispanic Black, non-Hispanic White; and tables B01001B and
                                    B01001H, adults 20 and older: Black, non-Hispanic White, each with a
                                    standard error (_se) from the published margins of error

DATA-05-eligibility-thresholds.csv  quantitative entry thresholds, 32 landmark trials; egfr_min
                                    is the NHANES proxy for a creatinine clearance criterion;
                                    ntprobnp_min_black_pg_ml is a lower floor for Black participants

DATA-06-nhanes-prevalence.csv       percent of non-Hispanic Black and White NHANES adults (20+)
                                    excluded at each cutoff; n = adults with the measurement

DATA-07-benchmarks.csv              ACS 2019-2023 national counts, adults 20 and older, with standard errors

DATA-08-landmark-trial-inclusion.csv  the 32 landmark trials: inclusion in the primary and adult-only
                                    analyses, reason for exclusion, sources checked

Trials and counts are from ClinicalTrials.gov unless race_source gives a PMID. A trial meeting
more than one landmark definition is assigned the lowest-numbered tier met (T1 label-pivotal,
T2 sponsor-run registration, T3 guideline-cited); "comparator" trials were screened but are
not landmark trials.

The analytic set is the 15 race-reporting landmark trials with US sites, other than PIONEER-OLE
(NCT03496168). SCOUT-HCM (ages 12-17) and VANISH (ages 8-45) enrolled minors; the
primary estimate is repeated without both, and the US ceiling without SCOUT-HCM.

Notes
  Counts are each trial's baseline population: 2,707 participants in the 15 analytic trials
  against 2,741 enrolled (VANISH main cohort 178 of 211; REDWOOD-HCM 95 of 96).
  VANISH, IMPROVE-HCM, ACACIA-HCM and SCOUT-HCM post no race data; their counts are from the
  primary reports (PMID in race_source). The VANISH report describes sites in four countries,
  so it is not treated as US-only. US enrollment is posted by country for four trials and
  published for SCOUT-HCM. The VANISH investigators provided its US enrollment by race
  (us_enrolled, us_white, us_black), used for the US-enrolled analysis and the six-trial ceiling.
  The site-county benchmark uses the adult columns of DATA-04; the all-ages columns give the
  earlier definition. REDWOOD-HCM reports age by cohort only.

  Race was not reported (unknown, not_permitted) for 127 participants in the analytic trials,
  21 of them in the five trials reporting US enrollment. The US ceiling counts participants
  recorded as Black and is repeated with those 21 counted as Black.

  Eligibility illustration: one NT-proBNP floor per trial (225 pg/mL for Black participants where
  specified); ACACIA-HCM's higher floor for participants with atrial fibrillation is not modeled.
  Hispanic sensitivity: all reported Hispanic participants are removed from the White count;
  trials not reporting ethnicity are unchanged.

  Tested with Python 3.11.15, numpy 2.4.6, pandas 2.3.3, scipy 1.17.1, statsmodels 0.14.6.

