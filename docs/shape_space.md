# Shape space (issue #7)

PCA on normalised lip shapes (#6). It turns 120 numbers per frame (40 lip points × 3) into a
handful of coordinates. Each coordinate is one independent way the lips move, such as
opening, or spreading versus rounding.

lipshape only provides the tool. Fitting it on the **training speakers** happens in
kmsav-pipeline.

## Usage

```python
import numpy as np

from lipshape import ShapeSpace

# shapes: (N, 40, 3) normalised lip shapes from training speakers only, e.g.
# np.concatenate([norm.transform(seq) for seq in training_clips])
space = ShapeSpace(variance=0.95)  # or n_components=10, or keep_all=True; whiten=False
space.fit(shapes, speakers=training_speaker_ids, meta={"divide_std": False})

coords = space.transform(norm.transform(seq))  # (T, k); NaN where there's no face
lips = space.inverse_transform(coords)  # (T, 40, 3): closest shape the space can represent
same = space.reconstruct(shapes)  # both steps, same layout as the input

space.explained_variance_ratio_  # per kept component
space.n_components_
space.save("space.npz")
space = ShapeSpace.load("space.npz")
space.speakers_, space.lipshape_version_, space.meta_
```

## Details

- **Choosing k.** Give one of `variance` (the fewest components reaching that fraction of
  the variance; default 0.95), `n_components`, or `keep_all=True`. Giving two is an error.
- **Upper limit on k.** With N frames there are at most N − 1 meaningful components (and at
  most 120). Asking for more is an error, rather than returning arbitrary zero-variance
  axes.
- **Fixed signs.** Each component is flipped so that its largest entry is positive, so
  refitting the same data gives identical components, not randomly flipped ones.
- **Whitening.** `whiten=True` scales each coordinate to unit variance over the training
  data, and `inverse_transform` undoes it. Off by default: it weights a 0.4% component
  the same as the 53% one.
- **Full spectrum kept.** `full_explained_variance_ratio_` covers every component, not just
  the kept ones, so you can see what another k would give without refitting.
- **Layouts.** Fit on `(N, 40, 3)` or `(N, 120)`:
  - `transform` takes any leading dimensions, e.g. `(clips, frames, 40, 3)`.
  - `inverse_transform` returns the layout the space was fitted on.
  - `reconstruct` returns the layout it was given.
  - A space fitted on `(N, 120)` only accepts flat input.
- **Missing frames.** NaN rows are skipped when fitting, and give NaN coordinates when
  transforming.
- **Implementation.** Plain NumPy SVD. Tests check it against scikit-learn's PCA.

### Saved file

`.npz`, readable without pickle. It holds:

- `mean`, `components`, `explained_variance` and `full_explained_variance_ratio`
- JSON with the lipshape version, the **speakers it was fitted on**, the settings, the
  number of training frames, the input layout and your `meta`
- a format version

Pass normaliser settings in `meta` (for example `{"divide_std": False}`), because the shapes
transformed later must be normalised the same way.

## Tests

`tests/test_shape_space.py`:

- **Done when: reconstruction error matches the discarded variance.** On data with a known
  spectrum, the mean squared reconstruction error on the training data equals the
  discarded variance exactly (relative error 1e-9; the (N − 1)/N factor is because
  variance is computed with N − 1). Checked for k = 1, 3, 8 and 20. On new data from the
  same distribution it matches within 10%.
- `keep_all` reconstructs exactly.
- `variance` picks the fewest components reaching it (0.5 to 1.0).
- Variances, variance ratios and axes match scikit-learn's PCA.
- Components are orthonormal, and their signs are fixed even when the data is reordered.
- Training coordinates are uncorrelated, with mean 0 and variance equal to
  `explained_variance_` (or 1 when whitened).
- Also covered:
  - layouts, NaN frames and bad settings
  - asking for more components than the data has
  - identical or empty data
  - using the space before fitting
  - save and load round trips (including speakers, version and meta), no pickle needed,
    and rejection of other format versions

## Results on KMSAV

148,150 good frames from the 28 speakers with at least 5 clips. Each speaker was aligned to
a per-speaker reference and normalised (without `divide_std`).

### How many components?

**Speaker split, as kmsav-pipeline will use it:** 22 speakers to fit, 6 unseen speakers to
test, over 5 random splits.

| Variance explained | Components needed |
| --- | --- |
| 80% | 3 |
| 90% | 4 |
| 95% (default) | 5–6 |
| 99% | 12–13 |

| k | Unexplained, training speakers | Unexplained, unseen speakers |
| --- | --- | --- |
| 5 | 5.1% | 6.0% |
| 8 | 2.7% | 3.6% |
| 10 | 1.8% | 2.3% |
| 12 | 1.0% | 1.3% |
| 15 | 0.5% | 0.6% |
| 20 | 0.2% | 0.3% |

**The space carries over to new speakers.** Unseen speakers are only slightly worse
represented than the speakers it was fitted on.

### Are the components real movement or noise?

Real lip movement is smooth at 25 fps, while tracking noise jumps from frame to frame. For
each component, the noise index is the frame-to-frame change relative to its overall
variation: 0 is perfectly smooth, 1 is pure noise.

| Component | Variance | Noise index | Mainly |
| --- | --- | --- | --- |
| PC1 | 53.1% | 0.03 | y (94%) |
| PC2 | 19.9% | 0.05 | **z (62%)** |
| PC3 | 10.8% | 0.06 | x (88%) |
| PC4 | 6.8% | 0.04 | x and z |
| PC5 | 4.1% | 0.08 | y |
| PC6–PC12 | 0.4–1.2% each | 0.02–0.08 | mixed |

All of the first 12 components are smooth, so even the 99% space is not modelling jitter.

### What the components look like

![First six components](img/shape_space_modes.png)

Each mode drawn at −2 SD (blue), the mean (black) and +2 SD (red), from the front (top) and
the side (bottom). The image is made from averaged shapes only, with no frames or faces.

- **PC1, opening (53%):** the lips part and the mouth moves down with the jaw.
- **PC2, opening with depth (20%):** opening together with the whole mouth moving back, away
  from the camera. See [Points for discussion](#points-for-discussion).
- **PC3, spread versus rounded (11%):** wide, flat lips against narrow ones.
- **PC4 and PC5 (7%, 4%):** smaller rounding and protrusion patterns, and the upper and
  lower lips moving differently from each other.

## Points for discussion

1. **`variance=0.95` gives only 5–6 components here; the README says about 8–12.** For
   research, a fixed `n_components` (for example 10 or 12, 98–99% of the variance) is
   better than a variance threshold. Then the dimensionality doesn't change between dataset
   versions or refits.
2. **PC2 is mostly depth (z),** MediaPipe's least reliable axis. It's smooth, so it isn't
   jitter, but it may come from MediaPipe's face model rather than the real lips: opening
   the mouth may move the model's lips back whatever the real lips do. Options: keep it
   (current), or try an x–y-only space and compare.
3. **Normaliser settings must match.** The space can't tell whether the shapes it gets were
   normalised with `divide_std`. kmsav-pipeline should record it in `meta` and check it.
