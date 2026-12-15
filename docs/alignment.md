# Rigid alignment (issue #5)

Removes head pose from a `LandmarkSequence` while keeping lip motion. For each frame, a
similarity transform (rotation, translation, uniform scale) is fitted to the rigid points
only, then applied to all 478 points. The lips and jaw take no part in the fit, so they
keep their motion relative to the head.

## Usage

```python
from lipshape import LandmarkSequence, align, reference_shape

seq = LandmarkSequence.load("clip.npz")
aligned = align(seq)  # reference built from this clip

# Per speaker: one reference from all of a speaker's clips (recommended, see below)
ref = reference_shape([seq_a, seq_b, seq_c])
aligned = align(seq_a, ref)

# Build the reference from good frames only
from lipshape import quality_flags

ref = reference_shape(seq, ~quality_flags(seq).any)
```

Lower-level: `lipshape.align.similarity_transform(src, dst)` returns a `Similarity` with
`scale`, `rotation`, `translation` and `apply(points)`. It works on one set of points or a
batch (one per frame), in 2D or 3D.

## What it does

1. **Rigid points.** `RIGID` is now 10 points: forehead (10, 151, 9), nose bridge (168, 6,
   197) and the four eye corners (33, 133, 362, 263). The temples were dropped; see
   [below](#the-temples-were-dropped-from-rigid).
2. **Fit (Umeyama, 1991).** A least-squares similarity transform from each frame's rigid
   points to the reference, in 3D. If the best orthogonal fit would be a mirror image, the
   closest proper rotation is used instead, so the face is never flipped.
3. **Reference shape.** The mean rigid shape over the chosen frames. Head pose changes from
   frame to frame, so a plain average would blur it. Instead the frames are aligned to each
   other first (generalised Procrustes analysis: align every frame to the current mean,
   recompute the mean, repeat until it stops changing). The mean keeps the input's average
   size.
4. **Orientation.** The reference is centred and rotated to best fit the same 10 points of
   MediaPipe's canonical face model (frontal, upright). Every reference, for every speaker,
   is then in the same pose. The 30 numbers are copied into `align.py` with attribution
   (Apache 2.0).
5. **Output.** A new `LandmarkSequence`:
   - `points`: frontal, upright, centred on the rigid points; x right, y down, z away from
     the camera.
   - Units are still pixels, at the reference's size. Scaling to inter-ocular distance is
     issue #6.
   - Invalid frames stay NaN.
   - `head_pose` and `blendshapes` are copied unchanged. `head_pose` still describes the
     original video, so run the quality checks before or after alignment; it makes no
     difference.
   - `meta["alignment"]` holds the rigid indices and the reference, so the alignment can be
     reproduced.

## Tests

`tests/test_align.py`, on a synthetic face given a random pose in every frame:

- **Rotate, scale and translate are undone exactly.** Every aligned frame is identical, for
  all 478 points, and matches the original frontal face (rotation within 1e-6).
- **A mouth-opening change survives unchanged.** The lower lip opens by a known amount in
  each frame. After alignment it moves by exactly that amount (times the reference's
  scale), straight down, and no other point moves.
- Known transforms are recovered in 2D and 3D, singly and in batches, and a mirror image
  gives a proper rotation.
- The reference is centred, upright and the same whatever pose the input was in.
- Per-speaker references, frame masks, invalid frames, save and load, input unchanged,
  and bad input.

## Results on 1,520 KMSAV clips

The same clips as the quality tests (every pilot clip with at least 10 frames with a face,
30 speakers). All 1,520 align in 13 s.

### Done when: the nose tip stays put

The nose tip is not a rigid point, so it is a fair check: if head pose is removed, it
should barely move. Mean distance from its average position, in inter-ocular distances:

| | Median clip | 90th percentile | 99th percentile | Frame-to-frame step |
| --- | --- | --- | --- | --- |
| Raw pixels | 0.080 | 0.221 | 0.490 | 0.015 |
| 2D alignment (x, y only)* | 0.030 | 0.075 | 0.134 | — |
| **3D alignment, per-clip reference** | **0.016** | **0.031** | **0.052** | **0.006** |
| 3D alignment, per-speaker reference | 0.016 | 0.031 | 0.051 | 0.006 |

\* Measured while the temples were still rigid points; 3D alignment scored 0.017 in that
run, so the comparison holds.

0.016 inter-ocular distances is about 1.6 px on these crops. Some of that is real, because
the nose tip moves slightly with the upper lip. **Met.**

2D alignment can only remove in-plane tilt, so turns and nods stay in. 3D is needed even
though z is noisy.

### Head angle

| Yaw (either way) | Frames | Nose tip drift (median) | Rigid-point fit error (RMS) |
| --- | --- | --- | --- |
| 0–10° | 70,260 | 0.012 | 0.007 |
| 10–20° | 52,112 | 0.012 | 0.007 |
| 20–30° | 33,622 | 0.015 | 0.008 |
| 30–40° | 24,994 | 0.016 | 0.009 |
| 40–50° | 7,459 | 0.025 | 0.014 |
| 50–90° | 3,817 | 0.035 | 0.017 |

Alignment holds up to about 40° and is two to three times worse beyond it, which matches
what the quality tests found about tracking. The 30° quality limit keeps clear of it.

### The temples were dropped from `RIGID`

Issue #3 flagged the temple points (21, 251) as possibly unstable. After alignment:

- Their fit error is about 0.020 inter-ocular distances, against 0.006–0.014 for the other
  rigid points.
- They sit on the face outline, which MediaPipe moves when the jaw opens. With them in the
  fit, the aligned nose tip moved with mouth opening (correlation −0.099 on average per
  clip); without them it was −0.052. Lip motion leaking into the fit is exactly what
  alignment must avoid.
- Nose-tip stability was the same with or without them (median 0.0165 vs 0.0164).

`RIGID_TEMPLES` still exists in `indices.py`, but it is no longer part of `RIGID`.
`lipshape overlay` draws `RIGID`, so it now shows 10 green points, not 12.

### Orientation across speakers

MediaPipe's own head pose gives an independent orientation for each frame, so each
speaker's reference can be compared with it:

| Orientation set by | Offset from MediaPipe (mean) | Variation between speakers (SD): yaw / pitch / roll |
| --- | --- | --- |
| Eye-corner line plus forehead-to-nose-bridge line (first version) | 8.4° pitch | 2.1° / 1.4° / 0.9° |
| **Fit to MediaPipe's canonical face (used)** | 2.8° pitch | 2.1° / 0.8° / 0.5° |

The first version depended on how much each person's forehead slopes back. Fitting all 10
points to one template halves the pitch and roll variation between speakers. Yaw still
varies by ±2° between speakers; see [Open questions](#open-questions).

Frame by frame, this alignment's rotation agrees with MediaPipe's to 3.3° (median over
speakers; 0.9° at best, 7.3° at worst). Issue #11 compares the two properly.

## Per-clip or per-speaker reference?

Both remove head pose equally well (table above). The difference is what the coordinates
mean:

- **Per clip:** each clip is in its own frame and at its own size. Two clips of the same
  speaker can differ slightly in rigid shape, scale and centre.
- **Per speaker:** all of a speaker's clips share one frame, so per-speaker normalisation
  (#6) and the speaker's mean lip shape are measured consistently.

**Recommendation:** per speaker in kmsav-pipeline, built from frames that pass the quality
checks. Per clip is fine for one-off use, such as evaluating a single generated video.

## Open questions

- **Yaw differs between speakers by about ±2°** relative to MediaPipe's head pose (range
  −4° to +5°). Either the references are slightly turned, or MediaPipe's pose is biased per
  person; this can't tell which. A 2° turn mixes about 3.5% of each lip point's depth into its
  sideways position. Small, but worth checking in #11.
- **Some mouth motion still leaks into the fit** (nose correlation −0.05 with opening).
  The forehead and eye corners also move slightly when speaking (brows, smiling). A
  weighted fit, or fewer points, could reduce it. Using only the inner eye corners made the
  nose even steadier, but that test favours points clustered round the nose, so it's not
  evidence on its own.
- **Rigid-point fit error could be a quality flag.** It rises when tracking goes wrong
  (strong yaw above). Not done here.
