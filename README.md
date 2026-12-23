# Story-world novelty and gaze after film cuts — analysis code

Secondary analysis of the studyforrest eye-tracking data (30 viewers, *Forrest Gump*).

## Data (public, not included)
- Eye gaze: OpenNeuro ds000113 — `sub-*/ses-movie/func/*recording-eyegaze_physio.tsv.gz` (scanner group, sub-01…20)
  and `sub-*/beh/*recording-eyegaze_physio.tsv.gz` (lab group, sub-22…36). Put them in `raw/`.
- Annotations: https://github.com/psychoinformatics-de/studyforrest-data-annotations (`segments/avmovie/`).
  Clone it into `annotations/` next to `code/` (scripts read `annotations/segments/avmovie/`). Run the scripts from the repository root; outputs go to `out/`.

## Run order

Python 3.11: `pip install -r requirements.txt`, then run each script from the repository root, e.g. `python code/prep.py`.

1. `prep.py` — cut table, saccade detection, cut-locked gaze arrays
2. `analyze.py` — planned analysis (ANALYSIS_PLAN_2026-12-20.md)
3. `timecourse.py` — gaze spread up to 6 s after cuts
4. `content_controls.py` — content covariates, shots since arrival (exploratory)
5. `novelty.py` — first visits vs returns (exploratory)
6. `redteam.py` — film time, bench removal, film halves, label-shuffle test
7. `influence.py` — leave-one-location-out, time since previous visit
8. `robust.py` — viewer resampling (`BIN50=1 NBOOT=2000 python robust.py`)
9. `heterogeneity.py` - first visits and returns by unit of location change, clustering, median regression (exploratory)
10. `review_checks.py` - checks added after internal review: early window by unit of change, position split, covariate balance (exploratory)
11. `export.py` — figure and table data

`results/` holds the outputs these scripts produced; every number in the manuscript comes from them.
The analysis plan was saved before outcomes were computed but was not publicly registered.
