# Quality flags and clip report (issue #4)

Finds frames that shouldn't be trusted. It reads a `LandmarkSequence` and never changes it.
The kmsav-pipeline filters will use it.

**Flagged frames are dropped, not whole clips.** The report gives the fraction of each clip
that is flagged, for the data card.

**Main limit:** a covered mouth is not detected if MediaPipe still finds the face. See
[Occlusion](#occlusion).

## Usage

```python
from lipshape import LandmarkSequence, QualityConfig, quality_flags, quality_report

seq = LandmarkSequence.load("clip.npz")

report = quality_report(seq)  # default thresholds
report = quality_report(seq, QualityConfig(max_yaw=35))  # looser yaw limit

flags = quality_flags(seq)  # per frame: flags.no_face, flags.pose, flags.tracking_jump
bad = flags.any  # (T,) True where any check fails
```

`quality_report` returns a JSON-serialisable dict. For the spk2 pilot clip (rounded):

```python
{
    "n_frames": 94,
    "no_face": 0.0,  # fractions of all frames
    "pose": 0.085,
    "tracking_jump": 0.0,
    "any": 0.085,  # fails at least one check; overlaps counted once
    "usable": 0.915,  # 1 - any
    "config": {...},  # the thresholds used
}
```

### Dropping phoneme transitions

The unit of analysis is the phoneme transition, so drop each transition that touches a
flagged frame and keep the rest of the clip. Frame `t` covers time `seq.timestamps_ms[t]`:

```python
import numpy as np


def transition_ok(seq, bad, start_ms, end_ms):
    """True if no flagged frame falls inside [start_ms, end_ms]."""
    t = seq.timestamps_ms
    return not bad[(t >= start_ms) & (t <= end_ms)].any()
```

This belongs in kmsav-pipeline, which owns the phoneme alignment. It is not part of lipshape.

## The checks

| Flag | Frame is flagged when |
| --- | --- |
| `no_face` | `valid` is False |
| `pose` | Yaw, pitch or roll is over its limit, or the frame has a face but no pose |
| `tracking_jump` | The frame is a one-frame spike: its lips are far from both neighbours while the neighbours agree with each other |

A `no_face` frame gets no other flag.

### Spike detection

For frame `t`, with `d(a, b)` the mean distance between the 40 lip points of frames `a` and
`b` (x and y only), divided by the clip's median inter-ocular distance:

```
score(t) = min(d(t-1, t), d(t, t+1)) - d(t-1, t+1)
```

Frame `t` is flagged when `score(t) > max_spike`.

- **A tracking error** jumps away and comes straight back. Both steps are large, but the
  neighbours agree, so the score is large.
- **Real movement**, even a fast /p/ or /b/ release at 25 fps, keeps going in one direction.
  The neighbours are then at least as far apart as either step, so the score is about zero
  or negative.
- **Head moves and cuts** are not flagged either, because they step and stay. In the earlier
  version, spk2's real head movement at frame 4 (0.24 inter-ocular distances in one frame)
  was flagged as a jump. It no longer is.

Limits of the rule:

- The first and last frame, and frames next to a gap with no face, have no score and are
  never flagged.
- A glitch lasting two or more frames is not a one-frame spike, so it may be missed.
- The score is an average over all 40 lip points. A glitch in only part of the lips is
  diluted: moving just the inner lip down by 8 px was not flagged on any pilot clip.

`lipshape.quality.spike_scores(seq)` returns the raw `(T,)` scores, NaN where there is no
score.

## Thresholds (`QualityConfig`)

| Setting | Default | Reason |
| --- | --- | --- |
| `max_yaw` | 30° | ±20° cut normal speech |
| `max_pitch` | 25° | Stricter than yaw: looking down squashes the vertical mouth opening, which is the main measure |
| `max_roll` | 20° | Not changed. Roll is an in-plane tilt that alignment removes exactly; no pilot clip goes past 10.4° |
| `max_spike` | 0.05 inter-ocular distances | See below |

**Why 0.05:** across all three pilot clips, normal speech never scores above 0.009. Each
clip was then given a fake glitch, shifting every landmark sideways in one frame:

| Glitch | spk1 | spk2 | spk3 |
| --- | --- | --- | --- |
| 5 px | missed | missed | missed |
| 7 px | caught | missed (score 0.050) | missed |
| 10 px | caught | caught | caught |

So a whole-face glitch of about 10 px (about 0.1 inter-ocular distances on these 224 px
crops) is caught. Smaller ones are not. Lowering `max_spike` catches smaller glitches,
leaving less margin above normal speech.

The full test on 1,557 clips is in [Testing the limits](#testing-the-limits-on-1557-clips).

## Head angles

`lipshape.quality.head_angles(seq.head_pose)` returns `(T, 3)` yaw, pitch and roll in degrees.
The rotation is split as `R = Ry(yaw) · Rx(pitch) · Rz(roll)`. In an unmirrored video:

| Angle | Positive means |
| --- | --- |
| Yaw | Face turned towards the image's right (the subject's left) |
| Pitch | Face tipped down |
| Roll | Head tilted anticlockwise in the image |

These directions were checked against how the nose and eye landmarks move in the pilot clips.

## Results on the pilot clips

| Clip | No face | Pose | Spike | Usable | Earlier (±20°, jump rule) |
| --- | --- | --- | --- | --- | --- |
| spk1 (199 frames) | 0% | 0% | 0% | **100%** | 100% |
| spk2 (94 frames) | 0% | 8.5% | 0% | **91.5%** | 77.7% |
| spk3 (85 frames) | 0% | 12.9% | 0% | **87.1%** | 74.1% |

spk2 peaks at 33° yaw and spk3 at 29° pitch, so both still lose those frames. Most of
their speech is now kept.

### Occlusion

The middle third of spk1 was covered with a flat block, then extracted again:

| Covered | No face | Caught? |
| --- | --- | --- |
| Whole face | 33.2% | Yes |
| Mouth only | 0% | **No** |
| Left half of the image | 0% | **No** |

When part of the face is hidden, MediaPipe fills in plausible landmarks and reports a
normal, smooth face. Nothing in the landmarks or pose shows the lips are invented, so these
checks can't catch a hand, microphone or food over the mouth.

This matters most for the mukbang domain, where food, spoons and hands all pass through the
mouth area. It is left for its own issue (draft below).

## Testing the limits on 1,557 clips

Every clip in the Wav2Lip project's KMSAV pilot (`kmsav_pilot_manifest.csv`): 30 speakers
(one per source video), 5 domains, 212,365 frames. All are 224×224 face crops at 25 fps.
Landmarks are in `data/kmsav_sample/` (not committed); extraction took 4 minutes on 8 cores.

### How much each limit keeps

Usable = has a face and passes the pose check, as a fraction of all frames. Roll is ±20°
in every row. 9.4% of frames have no face at all, so 90.6% is the most any setting can keep.

| Yaw | Pitch | Usable | Beauty | Interview | Issues | Mukbang | Science | Speakers under 50% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20° | 20° | 53.6% | 53.3% | 44.7% | 32.0% | 57.9% | 70.2% | 12 of 30 |
| **30°** | **25°** | **70.1%** | 66.6% | 65.8% | 52.1% | 69.1% | 83.6% | 7 |
| 30° | 20° | 68.5% | 66.1% | 65.6% | 48.5% | 63.1% | 83.4% | 8 |
| 35° | 25° | 77.9% | 70.9% | 78.1% | 68.2% | 71.8% | 85.9% | 6 |
| 35° | 20° | 76.2% | 69.8% | 77.9% | 64.5% | 65.6% | 85.7% | 6 |

At the current defaults (bold), yaw causes most of the flags: 17.1% of frames with a face
fail on yaw, 2.2% on pitch and 1.4% on roll. Almost every pitch failure is looking down
(4,711 frames down, 50 up).

### Does tracking get worse as the head turns?

A 3D distance doesn't change when the head rotates. So if tracking holds up, mouth width
(corners 61–291) divided by eye distance should stay the same at every angle, and so should
how much the inner-lip opening (13–14) varies. Each speaker is compared with their own
frontal frames (yaw and pitch both within ±10°). Medians across speakers, with bins
skipped for speakers with fewer than 100 frames in them:

| Yaw (either way) | Frames | Width vs frontal | Opening variation vs frontal |
| --- | --- | --- | --- |
| 0–10° | 68,789 | 1.00 | 1.00 |
| 10–20° | 48,533 | 1.00 | 0.96 |
| 20–30° | 31,776 | 1.02 | 0.94 |
| 30–35° | 16,089 | 1.03 | 0.92 |
| 35–40° | 7,740 | 1.05 | 0.94 |
| 40–50° | 6,533 | 1.07 | 0.79 |
| 50–70° | 2,871 | 1.06 | 0.83 |

| Pitch (+ is down) | Frames | Width vs frontal | Opening variation vs frontal |
| --- | --- | --- | --- |
| −20 to −10° | 5,307 | 1.00 | 0.90 |
| −10 to 0° | 86,450 | 1.02 | 1.04 |
| 0–10° | 74,239 | 1.01 | 0.96 |
| 10–20° | 13,095 | 0.99 | 0.79 |
| 20–25° | 1,694 | 0.91 | 0.61 |
| 25–30° | 1,010 | 0.89 | 0.51 |
| 30–40° | 134 | 0.90 | 0.37 |

- **Yaw degrades slowly.** Width reads a little too wide as the head turns: 2–3% at 30°,
  5% at 35–40°. Mouth movement holds until about 40°, then drops by about a fifth.
- **Looking down degrades sooner and harder.** Past 20°, width reads 9–11% too narrow and
  the opening varies only half as much. Few speakers have frames this far down (4, then 3,
  then 1), so these rows are less certain.

### Checked by eye

Contact sheets of random frames, one per speaker, with the lip contours drawn and the mouth
zoomed:

- **Yaw 25–40°:** contours sit on the lips. The far half of the mouth is foreshortened but
  plausible.
- **Yaw 45–60°:** the near outline is right, but the far corner and inner lip are mostly
  guessed.
- **Pitch 20–35° down:** this is the important one. Many of these frames are not speech:
  drinking from a glass, a hand over the mouth or chin (contour invented over the hand),
  eating, and one frame where the face had left the crop. The rest look fine. So looking
  down mostly picks out eating, drinking and occlusion, not just a squashed mouth. That
  also explains part of the drop in mouth movement above.

**One speaker looks down all the time:** foHGym4mQR8 (issues domain) has a median pitch of
24.8° (10th–90th percentile 11.5–33.2°), and their frames at 20–25° look fine. Any pitch
limit below about 30° removes most of this speaker. That cost is real, but it is one
speaker.

### Spike check

Normal speech scores almost nothing (99.9th percentile 0.00, i.e. below 0.005). 20 frames
out of about 205,000 score above 0.05. Looking at each one with its neighbours:

- **Top 4 (0.17–0.53): real one-frame errors.** A contour breaks off the lips, or one
  frame of the crop jumps.
- **Most of the rest (0.05–0.07): the face crop jumping for one frame** (black borders show
  at the edge), while the landmarks stay correctly on the face. This is a fault in how the
  clips were cropped, not in tracking, and alignment (#5) will remove it. Flagging these
  costs nothing worth worrying about.
- **A few are blurry or nearly lost faces**, where every frame is poor anyway.

`max_spike = 0.05` stays.

### Decision

All defaults stay. Yaw stays at 30° rather than 35°: the stricter limit is worth the
lost frames, to keep the width bias at or below about 2%. Pitch stays at 25° to keep
foHGym4mQR8. Eating, drinking and hands over the mouth go to the occlusion issue instead.

Evidence for each setting:


| Setting | Kept | Evidence |
| --- | --- | --- |
| Yaw | 30° | 35° would keep 7.8% more frames (77.9% vs 70.1%). The cost is a 2–3% width bias, and contours that still look right. Past 40°, tracking clearly gets worse. |
| Pitch | 25° | 20° would drop 1.6% more frames, mostly mukbang eating and drinking, but would also drop most of foHGym4mQR8's normal speech. |
| Roll | 20° | Fine. Only 1.4% of frames fail it. |
| Spike | 0.05 | Fine. Every flag checked was a real error or a crop jump. |

### Other findings for kmsav-pipeline

- **9.4% of frames have no face**, and it varies a lot by speaker: up to 45.6%
  (tL9j8iqAyGQ, who is often in profile beyond what MediaPipe can track).
- **Some source clips have one-frame crop jumps.** They are worth fixing upstream if the crops
  are ever rebuilt.

## Draft issue: occlusion check

> **Flag frames where something covers the mouth**
>
> MediaPipe Face Landmarker invents plausible lips when the mouth is covered, so #4's checks
> miss it. Test: covering spk1's mouth for a third of the clip flagged 0% of frames.
>
> **Tasks**
> - [ ] Run MediaPipe Hand Landmarker on each frame; flag frames where a hand overlaps the
>   mouth region (outer lip contour, padded)
> - [ ] Add an `occluded` flag to `QualityFlags` and the report, with its settings in
>   `QualityConfig`
> - [ ] Hand-check a sample, weighted towards mukbang, to see what hand detection misses
>   (food, spoons, cups, microphones)
>
> **Done when**
> - A clip with a hand over the mouth is flagged, and the hand-checked miss rate is written
>   down.

## What changed

- `src/lipshape/quality.py`: `QualityConfig`, `QualityFlags`, `head_angles`, `spike_scores`,
  `quality_flags`, `quality_report`
- `src/lipshape/__init__.py`: exports the config and the two quality functions
- `tests/test_quality.py`: synthetic clips, covering default pose limits, glitches against
  real movement (steps, steady slides, a fast mouth opening), gaps and edge cases. The pilot
  clips aren't committed, so CI doesn't run on them.
- `docs/conventions.md`, `docs/extraction.md`: link here

Compared with the first version:

| Setting | Was | Now |
| --- | --- | --- |
| Pose | ±20° on every axis | Yaw ±30°, pitch ±25°, roll ±20° |
| Clip rule | Clip fails if more than 10% of frames are flagged (`passed`, `max_bad_fraction`) | Removed; drop flagged frames and report `usable` |
| Jump | Any frame-to-frame lip move above 0.2 IOD (`max_jump`) | One-frame spike, score above 0.05 IOD (`max_spike`) |

## "Done when"

- Good clip has no flags: **met** (spk1).
- Head-turned frames are flagged: **met** (spk2 and spk3).
- Occluded frames are flagged: **partly met**. Yes when the face is lost, no when only the
  mouth or half the face is covered. Left for the occlusion issue.
