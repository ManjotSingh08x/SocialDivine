# Failure analysis (team 4389)

Where and why the frozen solution fails or declines. Two runs, both on the Jetson Orin NX 16 GB at 15 W with the
kit harness:

- **Evidence run**: `evidence/results.csv`, the frozen solution (`MIN_INLIERS` = 30) on all 500 development frames;
  the development search centre equals the ground truth.
- **Held-out run**: the 440 frames not used to fit anything, search centre moved up to 5 km from the truth
  (`tools/perturb_sc.py --seed 1`), as at the blind evaluation; pretrained model, served at `MIN_INLIERS` = 40.

Tables come from `tools/failure_report.py` (outcome of every frame, from the solution's own per-frame log of every
candidate it tried); the variants in `evidence/ablation_study.csv` come from the same logs (`tools/ablation.py`).
Outcomes: `hit_Ns` = answered within N sigma; `wrong_*` = answered beyond 8 sigma (-20); `declined_had_good` =
`no_match` although a tried candidate was within 4 sigma; `declined_no_good` = `no_match`, no tried candidate within
4 sigma (retrieval did not bring the right area into the 16 candidates).

## 1. Summary

| | evidence run (500) | held-out run (440) |
|---|---:|---:|
| answered | 155 (31.0 %) | 130 (29.5 %) |
| within 1 sigma / 2 sigma / 4 sigma | 125 / 27 / 2 | 105 / 25 / 0 |
| **wrong (-20)** | **1** | **0** |
| declined, right area among the candidates | 90 | 93 |
| declined, right area not among the candidates | 255 | 217 |
| points | 1398 | 1200 (1354 replayed at T = 30, 0 wrong) |

**The system fails by declining, not by answering wrongly.** Two thirds of the frames get `no_match`. In about
three quarters of those, retrieval never put the right area among the 16 candidates; in the rest, the right area
was found but its fit was too weak for the reject rule.

## 2. The one wrong answer

`7de48d4876f54e20a9dc1e49f51799c2.png` (evidence run), 351 m AGL, near nadir, one of the 60 tuning frames.
Retrieval was poor (no candidate near the truth), and candidate rank 10 gave a fit with exactly **40 inliers** of
1397 matches (ratio 0.029), rotation 0.7 deg and **scale 1.394**, just inside the accepted 0.7-1.4. The answer is
2.6 km from the truth. Any T up to 40 accepts it, so the T = 40 -> 30 change did not cause it (the evidence variants
give this 1 wrong answer for every T from 30 to 40).

What we checked: tightening the scale range to 0.75-1.33 removes this answer but creates a wrong answer on the
held-out run (the best passing candidate changes), and costs 3-8 right answers. We kept the range. The pattern
(inliers at the threshold, scale at the edge, very low inlier ratio, poor retrieval score 0.10) is what a calibrated
confidence over several features should catch, rather than one more hard threshold.

## 3. Altitude: low frames are the main loss

Evidence run:

| group | n | hit_1s | hit_2s | hit_4s | hit_8s | wrong_retrieval | wrong_fine | declined_had_good | declined_no_good | no_candidates | error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100-200 m | 322 | 34 | 0 | 1 | 0 | 0 | 0 | 72 | 215 | 0 | 0 |
| 200-300 m | 88 | 54 | 16 | 1 | 0 | 0 | 0 | 6 | 11 | 0 | 0 |
| 300-500 m | 90 | 37 | 11 | 0 | 0 | 1 | 0 | 12 | 29 | 0 | 0 |

Held-out run (prior moved):


| group | n | hit_1s | hit_2s | hit_4s | hit_8s | wrong_retrieval | wrong_fine | declined_had_good | declined_no_good | no_candidates | error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100-200 m | 285 | 25 | 0 | 0 | 0 | 0 | 0 | 74 | 186 | 0 | 0 |
| 200-300 m | 76 | 48 | 13 | 0 | 0 | 0 | 0 | 8 | 7 | 0 | 0 |
| 300-500 m | 79 | 32 | 12 | 0 | 0 | 0 | 0 | 11 | 24 | 0 | 0 |

At 100-200 m AGL (two thirds of the frames) the footprint is roughly 100-160 m across, mostly fields, scrub and
village edges. The right area is among the 16 candidates on only about a third of these frames (215 of 322 have no
good candidate in the evidence run), and only 35 of 322 are answered. From 200 m up, most frames are answered
(120 of 178 in the evidence run, 119 of them right). Why: a small footprint at the finest tile levels (0.57-0.8 m/px) has little
layout for a global descriptor to recognise across the thermal/optical gap, and many near-identical field patterns
compete inside a 5 km radius. The development set stops at 351 m, so frames above that are untested.

## 4. Retrieval: where the right area ranks

Rank of the first tried candidate within 4 sigma of the truth (evidence run):

| rank | images |
|---|---:|
| 1 | 89 |
| 2-3 | 47 |
| 4-8 | 62 |
| 9-16 | 46 |
| none tried | 256 |

Top-1 retrieval is within 8 sigma on only 55 of 500 frames, so matching many candidates is essential: with 1
candidate the held-out score falls from 1354 to 482 points, with 3 to 774 (`ablation_study.csv`, group B). Almost one in
five of the good candidates ranks 9-16 (46 of 244), which is why `TOP_K` went from 8 to 16 once XoFTR in fp16 made it fit in time.
No frame was stopped by the 24 s budget in the evidence run (12 of 440 in the held-out run, almost all with no good
candidate left to try).

## 5. Right area found, answer refused

Evidence run, 90 frames: inliers of the best right candidate.

| inliers | images |
|---|---:|
| <15 | 33 |
| 15-19 | 17 |
| 20-24 | 16 |
| 25-29 | 15 |
| >=30 | 9 |

Its failed checks: inliers 81, scale 66, rot 35, inside 4.

These are refused mostly for too few inliers (81 of 90 below 30) and often also a homography scale outside
0.7-1.4 (66), i.e. the matcher found the place but with a weak or distorted fit. Lowering T further adds wrong
answers faster than right ones (evidence variants: T = 25 gives 5 wrong, T = 20 gives 22; held-out: first wrong at
T = 24), so these frames are the target of the calibrated confidence and of better matching inputs, not of a lower
threshold.

## 6. Camera tilt


| group | n | hit_1s | hit_2s | hit_4s | hit_8s | wrong_retrieval | wrong_fine | declined_had_good | declined_no_good | no_candidates | error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| <5 deg | 152 | 40 | 10 | 1 | 0 | 1 | 0 | 26 | 74 | 0 | 0 |
| 5-15 deg | 302 | 81 | 17 | 0 | 0 | 0 | 0 | 52 | 152 | 0 | 0 |
| >=15 deg | 46 | 4 | 0 | 1 | 0 | 0 | 0 | 12 | 29 | 0 | 0 |

At 15 deg or more from nadir only 5 of 46 frames are answered. The flat-ground warp at AGL = `alt` stretches the far
side of the frame, and errors in the attitude or in the flat-ground assumption grow with tilt, so the fits fail the
inlier and scale checks.

## 7. Why declined frames fail the checks

Failed checks of the best candidate of every declined frame (a frame can fail several):

| check | images |
|---|---:|
| inliers | 330 |
| scale | 252 |
| rot | 145 |
| inside | 18 |

The inlier count rejects nearly every declined frame; the scale and rotation checks reject wrong areas that still
reach many inliers. Removing the scale check on the held-out run adds 4 wrong answers; using the inlier count alone
adds 7 (`ablation_study.csv`, group B). The checks are what keep wrong answers at 0-1 while answering 30 % of
frames.

## 8. Conditions the development set does not cover

The development frames are daytime-like LWIR over one mixed rural/peri-urban area, up to 351 m AGL, and the map is
one cloud-free scene. Expected behaviour where we have no measurements:

| Condition | Expected effect | Expected behaviour |
|---|---|---|
| Open water, featureless terrain | no stable structure for descriptor or matcher | few inliers -> `no_match` |
| Cloud or haze in the satellite map | texture masked in the crop | fewer inliers -> mostly `no_match` |
| Night imagery | thermal contrast inverts relative to day; retrieval degrades more than matching | more `no_match` |
| Seasonal change | vegetation and moisture change both modalities | lower retrieval recall |
| High altitude (above 351 m) | larger footprint, coarser GSD; tile levels reach 18 m/px | untested |
| Strong relief, buildings | flat-ground warp is wrong | scale / rotation checks reject |

## 9. What we will change (final evaluation)

1. Low altitude: search two tile levels around the query scale, re-rank candidates by matcher inliers, and test
   in-domain fine-tuning of the retrieval descriptor (the external RGB-thermal fine-tune tied end to end:
   1203 vs 1200 points).
2. Refused-but-right frames and the borderline wrong answer: a calibrated confidence (inliers, scale, rotation,
   inlier ratio, retrieval score) with the threshold set at the break-even point of the -20/+10 scoring.
3. Tilt and relief: a DEM-based AGL and an orthorectified query.
