# Interpretable measures and temporal smoothing (issue #8)

Four lip measures per frame that you can read directly, alongside the PCA shape space (#7).
Short gaps are filled and everything is smoothed over time.

## Usage

```python
from lipshape import align, compute_measures

m = compute_measures(align(seq))  # window=5, polyorder=2, max_gap=3
m["aperture"]  # (T,) in inter-ocular units; NaN where there's no value
m["aperture_velocity"]  # (T,) inter-ocular units per second
m.values, m.velocity  # (T, 4), columns in m.names
m.valid, m.interpolated  # (T,) masks

# Recommended for velocities (see below): same smoothed values, far better velocities
m = compute_measures(align(seq), velocity_polyorder=3)
```

The pieces work on any `(T, ...)` array, including shape-space coordinates:

```python
from lipshape.measures import interpolate_gaps, raw_measures, smooth

values, valid, filled = interpolate_gaps(coords, seq.valid, seq.timestamps_ms, max_gap=3)
smoothed = smooth(values, valid, seq.fps, window=5, polyorder=2)
velocity = smooth(values, valid, seq.fps, window=5, polyorder=3, deriv=1)
```

## The measures

All are in inter-ocular units, on aligned points (#5, scaled as in #6).

| Measure | Definition | KMSAV median (5–95%) |
| --- | --- | --- |
| `aperture` | Inner upper to inner lower lip, 13–14 (3D distance) | 0.042 (0.007–0.145) |
| `width` | Mouth corner to mouth corner, 61–291 | 0.567 (0.474–0.643) |
| `jaw` | Nose tip to chin, 1–152 | 0.973 (0.882–1.070) |
| `protrusion` | How far the lip centre (outer midpoints 0 and 17) is in front of the mouth corners, along the aligned face's camera axis. Positive = nearer the camera. | 0.190 (0.162–0.225) |

- The first three are distances, so head rotation doesn't affect them. They still need
  alignment, because the scale comes from the alignment reference.
- Protrusion is measured along the depth axis of the aligned face. Depth is MediaPipe's
  noisiest axis, so treat it as a rough proxy. It also includes a fixed offset from each
  person's lip shape. Compare changes within a speaker, not values between speakers.
- The measures are **not** speaker-normalised. Subtract a speaker's mean if you need that.

## Processing

1. **Raw measures** per frame. NaN where there's no face.
2. **Gap filling.** Runs of up to `max_gap` (3) invalid frames with a valid frame on both
   sides are filled by linear interpolation in time. Longer gaps, and gaps at the start or
   end, stay NaN. `interpolated` marks the filled frames.
3. **Savitzky–Golay smoothing** (`window=5`, `polyorder=2`).
   - Each run of valid frames is filtered on its own, so nothing is smoothed across a gap.
   - Runs shorter than the window use the longest odd window that fits. Runs too short even
     for that are left as they are, with NaN velocities.
   - Smoothed aperture, width and jaw are clipped at 0, because the filter can overshoot
     slightly below it.
4. **Velocities** come from the same filter with `deriv=1`, using a frame interval of
   `1 / fps`. With `smoothing=False`, values are left raw and velocities are central
   differences.

## Done when: aperture drops to near zero during a bilabial

**This still needs you to listen.** No speech recogniser is installed on this machine to
time the words, and I can't hear audio. What I checked instead, on pilot clip spk1:

- **Every closure the trace shows is a real closure.** There are 13 local minima of the
  smoothed aperture. In the zoomed mouth crops, the lips are closed at all of them except
  one (frame 170, aperture 0.049), where they are almost closed. Most minima are between
  0.002 and 0.011 inter-ocular distances (well under 1 px on this 224 px crop).
- **Several closures fall in the short silences a /p/ or /b/ makes.** At frames 74 (2.96 s),
  140 (5.60 s) and 145 (5.80 s), the aperture is at most 0.010 while the audio drops 15–22 dB
  in the middle of speech, as a closed bilabial stop does. The transcript ("만약 이걸
  사람들이 프로그램을 짜서 만든다 그러면, 자 벽에 부딪히면 …") has many bilabials (ㅁ, ㅂ, ㅍ),
  but without word timings I can't match each closure to a letter.
- **Wide openings during silence are real.** From 6.0 to 6.8 s the trace says the mouth is
  open (about 0.12) while the audio is silent. The video confirms the speaker pauses with
  the mouth open.

**To finish the check:** watch `data/pilot/out/<clip>_aperture_review.mp4` (one per pilot
clip; not committed). Each shows the zoomed mouth with the lip contours, the aperture trace
with a moving cursor, and the original audio. Check that the trace touches zero on ㅁ, ㅂ and
ㅍ. In spk1, "만약" at about 0.4 s is the first one.

## Results on KMSAV

1,520 clips (207,853 frames), aligned to per-speaker references.

### Gap filling

- 15,587 frames have no face. Filling gaps of up to 3 frames recovers 2,765 of them (17.7%).
- Most interior gaps are one frame long: 2,051 one-frame, 207 two-frame and 100 three-frame
  gaps, against 402 longer ones.

### Is smoothing needed?

MediaPipe's measures are already smooth. In the noise index (as in #7: frame-to-frame
change relative to overall variation; 0 = smooth, 1 = pure noise), smoothing with
window 5 lowers aperture from 0.077 to 0.053, width from 0.025 to 0.016, jaw from 0.038 to
0.024 and protrusion from 0.027 to 0.016. That's a modest gain. Protrusion is no noisier
than the others, despite using depth.

### What smoothing costs

**Closures.** 3,373 closures (local aperture minima below 0.01):

| Window | Median rise | 90th percentile | Still below 0.01 |
| --- | --- | --- | --- |
| 3 (with polyorder 2, no smoothing at all) | 0 | 0 | 100% |
| **5 (default)** | 0.0005 | 0.0075 | 77% |
| 7 | 0.0016 | 0.0134 | 62% |

Window 5 keeps most closures near zero, but lifts about a quarter of them (mostly
one-frame ones) above 0.01. **For detecting bilabials, use raw values, or a threshold of
about 0.02 on smoothed ones.**

**Fast movement.** How much of a sine movement survives, at 25 fps:

| Frequency | Values, window 5 | Values, window 7 | Velocity, polyorder 2 (default) | **Velocity, polyorder 3** |
| --- | --- | --- | --- | --- |
| 2 Hz | 0.99 | 0.98 | 0.86 | 1.00 |
| 3 Hz | 0.97 | 0.89 | 0.71 | 0.99 |
| 4 Hz | 0.93 | 0.71 | 0.53 | 0.97 |
| 5 Hz | 0.84 | 0.43 | 0.34 | 0.93 |
| 6 Hz | 0.70 | 0.12 | 0.17 | 0.87 |

How real lip movement is spread over frequency (KMSAV aperture, 1,172 segments of at least
64 frames):

| Frequency | Aperture variance | Velocity variance |
| --- | --- | --- |
| 0–2 Hz | 76.5% | 17.2% |
| 2–4 Hz | 17.1% | 29.6% |
| 4–6 Hz | 4.0% | 19.1% |
| 6–8 Hz | 1.3% | 11.8% |
| 8–12.5 Hz | 1.1% | 22.3% (partly tracking noise) |

- **Values:** 94% of aperture variance is below 4 Hz, where window 5 keeps 93% or more. The
  default is fine for values.
- **Velocities:** about half the velocity variance is above 4 Hz, where the default
  (polyorder 2) keeps only a third to a half. So **default velocities are substantially
  too small.** `velocity_polyorder=3` keeps 93–97% up to 5 Hz. With window 5 it leaves the
  smoothed values exactly as they are (except within 2 frames of a run's ends).
- **Window 7** would cut real movement, even at 4 Hz.

## Tests

`tests/test_measures.py`:

- All four measures are exact in inter-ocular units for synthetic faces in random head
  poses, and the protrusion sign is right.
- Gaps of up to 3 frames are filled linearly in time; longer gaps and gaps at the ends are
  not.
- Smoothing:
  - quadratics pass through unchanged, and their velocity is exact
  - noise is reduced
  - nothing is smoothed across a gap
  - short runs are handled
- Velocity gains for polyorder 2 and 3 match the theory (table above).
- End to end: a 2 Hz opening and closing with gaps of 1, 3 and 4 frames.
- Smoothed distances are never negative, `smoothing=False` works, and bad settings and names
  are rejected.
