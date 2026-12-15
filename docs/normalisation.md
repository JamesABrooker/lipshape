# Scale and per-speaker normalisation (issue #6)

Two steps after alignment (#5):

1. **Scale by inter-ocular distance.** Divide by the distance between the outer eye corners
   (33–263), so face size in pixels no longer matters.
2. **Remove each speaker's mean lip shape.** People's resting lip shapes differ. Subtracting
   each speaker's mean leaves only how their lips move. Optionally, also divide by how much
   each speaker moves their lips.

The output is the input to the shape space (#7).

## Usage

```python
from lipshape import SpeakerNormaliser, align, quality_flags, reference_shape

# Align every clip of a speaker to one per-speaker reference (see alignment.md)
aligned = {}
good = {}
for speaker, clips in clips_by_speaker.items():
    masks = [~quality_flags(c).any for c in clips]
    ref = reference_shape(clips, masks)
    aligned[speaker] = [align(c, ref) for c in clips]
    good[speaker] = masks

norm = SpeakerNormaliser().fit(aligned, frames=good)  # divide_std=True to also scale
norm.save("speakers.npz")

norm = SpeakerNormaliser.load("speakers.npz")
shapes = norm.transform(aligned["spk01"][0])  # (T, 40, 3); speaker from meta by default
shapes = norm.transform(aligned["spk01"][0], "spk01")  # or name it
lips = norm.inverse_transform(shapes, "spk01")  # back to inter-ocular units
```

Also available:

- `scale_to_iod(seq)`: the whole aligned sequence in inter-ocular units.
- `lipshape.normalise.lip_shapes(seq)`: the 40 lip points in inter-ocular units, without
  removing any mean.
- `norm.speakers`, `norm.mean_shape(speaker)`, `norm.n_frames(speaker)`.

## Details

### Scaling

- The scale is the eye distance of the **alignment reference**, not of each frame. After
  alignment, every frame's rigid points sit on the reference. Measuring each frame instead
  would add eye-tracking noise to every lip point.
- Unaligned sequences are refused: alignment is what makes the scale meaningful.
- `meta["iod_px"]` records the distance divided by. Scaling an already scaled sequence
  changes nothing.

### Lip shape

- The 40 points of `LIPS_ALL`, in x, y and z, as a `(T, 40, 3)` array. Reshape to
  `(T, 120)` for PCA.
- Frames without a face are NaN.
- Jaw and nose measures are not part of the shape. They come from aligned points in #8.

### Mean and spread

- **Mean:** the average lip shape over the speaker's frames. Every frame counts equally, so
  longer clips weigh more. Frame masks (for example from `quality_flags`) choose which frames
  count.
- **Spread (only with `divide_std=True`):** one number per speaker, the RMS distance of the
  lip points from their mean position. It is deliberately not one number per coordinate:
  that would blow small, noisy coordinates (such as depth at the mouth corners) up to the
  size of real movement, and PCA would then model the noise.

### Errors

| Situation | Error |
| --- | --- |
| Speaker not fitted | `UnknownSpeakerError`, naming the speaker and listing some that were fitted |
| `transform` or `save` before `fit` | `NotFittedError` |
| No speaker given and none in `seq.meta` | `ValueError` |
| A speaker with no usable frames, or masks that don't match | `ValueError` |
| `divide_std=True` and a speaker whose lips never move | `ValueError` |
| A file from a different format version or lip-point set | `ValueError` on load |

### Saved file

A compressed `.npz` holding:

- `means` `(S, 40, 3)`, `stds` `(S,)` and `n_frames` `(S,)`
- the speaker IDs, `divide_std`, the lip-point indices and the lipshape version, as JSON
- a format version

It contains no landmarks or video.

## Tests

`tests/test_normalise.py`. Synthetic speakers each have their own face, lips, face size,
amount of movement and head poses, and are aligned with #5's code:

- **Done when:** after normalisation, each speaker's mean lip shape is 0 (to 1e-9), with and
  without `divide_std`. With it, every speaker's spread is 1. Without it, the spread is
  unchanged.
- Scaling puts the eye corners 1 apart, and the same face at two sizes gives the same lip
  shapes.
- Lip movement is unchanged: frame-to-frame changes and mouth opening are identical.
- `inverse_transform` undoes `transform`.
- Covered as well:
  - frame masks and invalid frames
  - speaker taken from `meta`
  - clear errors for an unfitted speaker, an unfitted normaliser and a missing speaker ID
  - save and load round trip, and rejection of another format version
  - refitting
  - bad input

## Results on KMSAV

The 28 speakers with at least 4 clips, out of the 1,557 pilot clips. Each speaker's clips
were aligned to one per-speaker reference, using frames that pass the quality checks.
**The normaliser was fitted on a random half of each speaker's clips and tested on the
other half**, so these numbers show how well a speaker's mean carries over to new clips.

| Lip shapes | Share of variance due to speaker | Speaker identified from one frame |
| --- | --- | --- |
| Aligned, pixels | 37.8% | 31.4% |
| + scaled by inter-ocular distance | 38.6% | 33.6% |
| **+ speaker mean removed** | **5.3%** | **9.6%** |
| + mean removed and divided by spread | 4.8% | 5.2% |

Guessing the speaker at random would be right 3.6% of the time (1 in 28). Speaker
identification is a nearest-mean classifier fitted on the other half of the clips.

- **Before normalisation, who is speaking explains 38% of lip-shape variance,** and the
  speaker can be picked out from a single frame a third of the time.
- **Removing the speaker mean takes that to 5%.** What's left is partly the halves' different
  content and partly error in each speaker's mean; this can't separate the two.
- **Scaling makes no difference here** only because these clips are all 224 px face crops,
  so faces are already roughly the same size. On uncropped video it is essential.
- **Speakers' amount of lip movement differs about two-fold** (spread 0.033 to 0.069
  inter-ocular distances; median 0.053). Dividing by it removes most of the remaining
  speaker signal: identification falls from 9.6% to 5.2%, close to chance.

### How much data a speaker needs

The error in a speaker's mean, estimated from a few random clips, compared with the mean
from all of them. Measured on speakers with at least 40 clips, and given as a fraction of
the speaker's own lip spread:

| Clips used | Median error | 90th percentile |
| --- | --- | --- |
| 1 | 0.55 | 1.21 |
| 2 | 0.46 | 0.94 |
| 3 | 0.37 | 0.74 |
| 5 | 0.26 | 0.49 |
| 10 | 0.17 | 0.34 |
| 20 | 0.11 | 0.21 |

With one or two clips, the mean can be as wrong as the speaker's whole range of movement.
Clips average 136 frames (5.4 s). **Use at least 5 clips (about 700 good frames) per
speaker, ideally 10.** In the pilot, two speakers have fewer than 4 clips (0fppXi4h5v8: 2,
ET54EeUHHig: 3). `norm.n_frames(speaker)` gives the count for filtering.

## Points for discussion

1. **Normalisation needs every speaker's own frames, test speakers included.** PCA (#7) is
   fitted on training speakers only, but the normaliser must be fitted on every speaker it
   will transform. It uses no labels, only the speaker's own video, as per-speaker
   normalisation does in speech recognition. It should still be stated in the methods.
2. **Evaluating generated video needs care.** If a generated clip is normalised with its own
   mean, any constant error in the generator is subtracted away (for example, a mouth that
   is always slightly too closed). Fit the stats on the real speaker's footage and
   transform the generated clip with that speaker's ID.
3. **Whether to divide by spread is a research choice, not a technical one.** It removes
   more speaker identity, but it also removes real differences in how much people
   articulate. That's useful if the question is about the shape of movements, but it hides
   the effect if the question is "does this speaker exaggerate?". The default is off, as in
   the issue.
4. **Minimum data per speaker.** lipshape doesn't enforce one. kmsav-pipeline should drop or
   flag speakers under about 5 clips.
