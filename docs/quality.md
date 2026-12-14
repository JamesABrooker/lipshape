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

**Still to test:** the pose limits and `max_spike` are based on three clips. Before filtering
the full dataset, check a sample of frames on either side of each limit by eye, and check
that the pitch limit doesn't drop speakers who habitually look down (for example, mukbang).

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
