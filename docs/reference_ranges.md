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
- **Our error is similar in size to the gap.** Median 3.3°, bias −2.8° vs SWIM-360 labels (`docs/m4_angles.md`). Camera tilt is now corrected from the pool's lines (2026-12-01, same doc). On SWIM-360 the cameras were tilted by up to ±3.8°, which moved the labeled trunk angle by 1–4°. The angle is signed (positive = hips lower), like these papers.

## Hip bend (leg sink): no source found

Nothing found yet for the angle we compute (180° minus shoulder–hip–ankle). Leg sink in the literature is mostly folded into trunk incline.

## Catch elbow: not verified

A figure of about 105° elbow flexion as "optimal" during the insweep is widely repeated. It traces to Mooney et al. 2016 (Sensors 16:18), which cites Payton, Baltzopoulos & Bartlett 2002 (J Appl Biomech 18:243–256). The primary paper's pages refused automated access, so its angle definition (included angle, where 180° is straight, or flexion from straight), the instant, and the sample are unknown. A coaching site's "about 90° at the catch" is guidance, not a measurement. Neither is in the config. Next step: get the Payton 2002 full text (library access) and check it.

Update (2026-12-01): the user supplied Psycharakis & Sanders 2010 (below). It summarises Payton et al. 2002 only as a **trunk-roll** study: a fin strapped to the back, a camera behind the swimmer, and how much trunk roll and arm rotations add to hand speed. It gives no elbow angle, so it neither confirms nor rules out the 105° figure. The Payton 2002 full text is still needed. Payton et al. 1999 (J Sports Sci 17:689–696, upper-limb kinematics with and without breathing) may also report elbow angles; it's unchecked.

## Body roll: one verified review (not measured by swimtrack)

Source: [Psycharakis & Sanders 2010](https://doi.org/10.1080/02640410903508847), *Body roll in swimming: A review*, J Sports Sci 28:229–236 (full text supplied by the user; 15 peer-reviewed studies, front crawl, almost all male). Roll is rotation about the body's long axis, which a side-on 2D view shows only indirectly. swimtrack doesn't compute it, and it isn't in v1 scope (CLAUDE.md), so nothing here is in `config/reference_ranges.toml`.

| quantity | population | value | primary source (as reported in the review) |
|---|---|---|---|
| shoulder roll, total left + right | 10 national/international men, 200 m maximal, non-breathing cycles | 106.6 ± 8.4° | Psycharakis & Sanders 2008 |
| hip roll, total left + right | same | 50.4 ± 12.3° | same |
| shoulder roll per side | same (all right-handed, right-side breathers) | left 57.1 ± 4.6°, right 49.6 ± 5.4° | same |
| hip roll per side | same | left 24.6 ± 8.1°, right 25.7 ± 6.0° | same |
| trunk roll (rigid trunk, 2D fin method) | healthy male swimmers | 54–66° | Beekman & Hay 1988; Payton et al. 1999; Liu et al. 1993 |
| shoulder / hip roll | 1992 Olympic 100 m, 5 finalists | 35.4 ± 2.5° / 8.3 ± 1.5° | Cappaert et al. 1995 (definition differs: relative to the body's long axis) |

What the review concludes that matters here:
- **Shoulders roll about twice as much as hips**, so shoulder roll and hip roll should be measured separately, not as one trunk roll.
- **Faster swimmers rolled their shoulders less** over a 200 m race (one study, n = 10). When fatigued, swimmers rolled their hips more but kept shoulder roll the same.
- **Asymmetry between sides is common** (about 6–8° on average) but wasn't linked to performance. The claim that more roll prevents shoulder injury wasn't supported by data.
- **Breathing vs non-breathing roll:** results disagree across studies.
- Definitions differ between studies (2D fin vs 3D joint vectors, against vertical vs against the body's long axis), so values aren't directly comparable.

Relevance to swimtrack: not a v1 output. In a side-on view, the vertical gap between the two shoulders (or hips) in the image grows with roll (about shoulder width × sin(roll)), so a rough roll estimate may be possible. SWIM-360 labels both shoulders and hips in every frame, so it could be validated there. MediaPipe's far-side shoulder and hip placement is the likely limit. Roll direction could also help with breathing side (M3), which isn't possible yet.

## Checked and not used (2026-12-01)

- **Burli, *Swimming stroke analysis and technique improvement via pose estimation*** (Vanderbilt Young Scientist Journal, high-school student article, [link](https://www.vanderbilt.edu/youngscientistjournal/article/swimming-stroke-analysis-and-technique-improvement-via-pose-estimation/)). MediaPipe on freestyle video, elbow angle and stroke count only. Uses an "ideal" pull-phase elbow of 80–100°, but the citations for it don't support it: one is an AI-for-sports-prediction paper, the other a leg-kick study. The printed angle formula measures the angle at the wrist, not the elbow. Accuracy figures (96%, 98%) have no ground truth described, and the swimmer count is inconsistent (20 sessions vs 50 swimmers). Not citable.
- **CT Yeh, *The "high elbow catch" technique in freestyle*** (anonymous coaching article on a cycling site, 2026, [link](https://ctyeh.com/articles/4783?lang=en)). Qualitative table of forearm angle to the water flow (about 90° = high elbow, 60–70° slightly dropped, under 45° severely dropped), and an unsourced "dropped elbow loses 20–40% propulsion". No references. Not citable. Useful only as a definition: early vertical forearm is about the **forearm's orientation** (near vertical, i.e. perpendicular to the direction of travel), not the shoulder–elbow–wrist angle swimtrack measures now.
