# Reference ranges for body-position cues (2026-12-01)

The values live in `config/reference_ranges.toml`. This page says what was searched, what was verified, and how the values compare with our own angles. **They are descriptive population values, not good/bad thresholds.** The report doesn't use them yet; turning them into flags needs a coach (M4 "done when").

## Trunk incline (body line): two verified sources

| population | n | when measured | trunk incline |
|---|---|---|---|
| competitive long-distance swimmers, 1.06 m/s ([Figueiredo et al. 2014](https://www.jssm.org/jssm-13-610.xml-Fulltext)) | 13 | end of insweep | 10.0–10.8° (SD about 3.8°) |
| non-expert men, 25 m maximal ([Costa et al. 2025](https://www.mdpi.com/2076-3417/15/12/6676)) | 18 | right-hand entry | about 15–16° |

Both use the shoulder–hip line against the horizontal in a 2D side view, which is the same definition as our `body` / `trunk` angle. Costa et al. also cite Zamparo et al. 2009 for competitive swimmers staying near 10° across speeds; that paper's full text wasn't accessible, so its numbers aren't in the config.

Caveats before comparing a swimmer to these:
- **The groups overlap.** 10 ± 3.8° and 15–16° are about 1.5 SD apart. One swimmer's value can't be put in a group with confidence.
- **Different instants.** The papers measure one instant per cycle (end of insweep, or hand entry). Our report gives a median over all frames in a pass. The trunk angle changes within a cycle, so this needs checking before comparing.
- **Our error is similar in size to the gap.** Median 3.3°, bias −2.8° vs SWIM-360 labels (`docs/m4_angles.md`), and the camera must be level. Correcting for camera tilt (water surface or lane line) comes first.

## Hip bend (leg sink): no source found

Nothing found yet for the angle we compute (180° minus shoulder–hip–ankle). Leg sink in the literature is mostly folded into trunk incline.

## Catch elbow: not verified

A figure of about 105° elbow flexion as "optimal" during the insweep is widely repeated. It traces to Mooney et al. 2016 (Sensors 16:18), which cites Payton, Baltzopoulos & Bartlett 2002 (J Appl Biomech 18:243–256). The primary paper's pages refused automated access, so its angle definition (included angle, where 180° is straight, or flexion from straight), the instant, and the sample are unknown. A coaching site's "about 90° at the catch" is guidance, not a measurement. Neither is in the config. Next step: get the Payton 2002 full text (library access) and check it.
