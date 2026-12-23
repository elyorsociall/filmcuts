# Analysis plan (written before any outcome was computed) — 2026-12-20

## Question
When a film cuts, does the viewer's eye respond to the *image change* only, or also to the *story-world change*
(new place, jump in time)? If story change adds cost beyond image change, the eye is driven by the viewer's
event model, not only by visual transients.

## Data
- studyforrest (OpenNeuro ds000113): 30 viewers of "Forrest Gump" (research cut, 8 segments), 1000 Hz gaze in
  movie-pixel coordinates (1280x546). Group A: 15 in MRI scanner. Group B: 15 in lab.
- Cuts and locations: Häusler & Hanke (2016) annotation (major_location > setting > locale; flow_of_time).
- Image-change covariates: studyforrest visual confound annotation (frame norm_diff, perceptual hash, brightness).

## Cut classes (comparing shot n to shot n-1)
- CONTINUITY: same major_location, setting and locale, flow_of_time == "0".
- BOUNDARY: any change of locale/setting/major_location, or flow_of_time != "0".
  - graded level: 1 = new locale only, 2 = new setting, 3 = new major location (time jumps coded separately).

## Exclusions (fixed in advance)
- Cuts with previous shot < 1.0 s or next shot < 2.0 s (window contamination).
- First 10 s of segments 2–8 (overlap with previous segment).
- Viewer-cut pairs with > 50% missing gaze in the analysis window.

## Outcomes (per cut, averaged over viewers)
- O1 saccade response: saccade-onset rate 100–500 ms after cut minus rate -500–0 ms.
- O2 synchrony loss: mean inter-viewer gaze dispersion (leave-one-out distance to others' median) 200–1200 ms
  after cut minus -500–0 ms.
- O3 (secondary) recovery: dispersion 1200–2000 ms minus baseline.

## Primary test
OLS on cuts: outcome ~ BOUNDARY + image change (norm_diff, phash distance, |Δ brightness|) + baseline dispersion
+ log(previous shot duration) + segment; HC3 robust SE. Confirm with: viewer bootstrap (resample viewers, 2000x),
and replication separately in Group A and Group B.

## What would falsify the "story matters" claim
BOUNDARY coefficient ~0 (CI including 0) once image change is controlled, or effect present in only one group.

## Added before outcomes were computed (same day)
- Image change is measured as Hamming distance between consecutive-frame perceptual hashes (144 bits), plus
  |Δ mean brightness|, |Δ left-right| and |Δ up-down brightness|. norm_diff is too coarse (steps of 1/36).
- Robustness covariate "target jump": distance between the viewers' median gaze -300–0 ms and 800–1200 ms
  around the cut (how far the attended content moved on screen). If the BOUNDARY effect survives this, it is not
  explained by attended content simply relocating.
