# lipshape

Turns talking-face video into a small set of numbers per frame that describe the **shape of
the lips**, with head pose and speaker differences removed.

For each frame you get:

- **12 shape coordinates** (PCA of the 3D lip contour), and their velocities
- **4 readable measures**: lip aperture, mouth width, jaw opening and protrusion, and their
  velocities
- **quality flags**: no face, extreme head pose, tracking jump

It isn't tied to any dataset or language.

## Why geometry instead of pixels?

Mouth pixels change with lighting, skin, camera, head pose and who is speaking. A model or
metric built on them can pick up any of those instead of articulation. Lip geometry lets us
remove head pose and each speaker's own lip shape explicitly, and check that it worked:

| Check | Result |
| --- | --- |
| Guess the speaker from one frame (28 speakers, chance 3.6%) | 71% before normalising, **12%** after |
| Tell /ɑː/, /iː/ and /uː/ apart on unseen speakers (chance 33%) | **84%** |
| Lips closed on /b/ and /p/ | **92%** (other words: 18%) |

![Vowels separate, and lips close on bilabials](docs/img/validation/fig5_articulation.png)

The first row is Korean (KMSAV); the others, and the figure, are English
([GRID](https://doi.org/10.5281/zenodo.3625687), CC BY 4.0). Details and limits:
[docs/validation.md](docs/validation.md).

## Install

```bash
pip install git+https://github.com/JamesABrooker/lipshape@v0.1.0
```

Python 3.10 or newer. The MediaPipe face model downloads on first use.

## Use

A single clip can't show what a speaker's neutral lips look like, so first **fit** on several
clips per speaker (5 or more is best), then **run** on any clip of those speakers.

```python
from lipshape import Pipeline
from lipshape.extract import extract

clips = {"S01": ["s01_a.mp4", "s01_b.mp4"], "S02": ["s02_a.mp4", "s02_b.mp4"]}
landmarks = {s: [extract(v, speaker=s) for v in videos] for s, videos in clips.items()}
pipe = Pipeline().fit(landmarks, train_speakers=["S01"])  # S02 is held out of the PCA
pipe.save("space.npz")

features = pipe.run("s02_a.mp4", speaker="S02")
features.coords[features.good]  # (frames, 12), only frames that passed the quality checks
features.save("features.npz")
```

Or from the command line, with a CSV of `speaker`, `video` and optionally `split`:

```bash
lipshape fit clips.csv -o space.npz
lipshape run input.mp4 --space space.npz --speaker S01 -o features.npz
```

Settings, the output format and adding speakers later: [docs/pipeline.md](docs/pipeline.md).

## Steps

| Step | Docs |
| --- | --- |
| 1. Extract 478 face landmarks with MediaPipe | [extraction](docs/extraction.md) |
| 2. Flag bad frames | [quality](docs/quality.md) |
| 3. Remove head pose, using points that don't move in speech | [alignment](docs/alignment.md) |
| 4. Scale by eye distance and subtract the speaker's mean lip shape | [normalisation](docs/normalisation.md) |
| 5. Project onto the PCA shape space | [shape space](docs/shape_space.md) |
| 6. Compute the measures, fill short gaps and smooth | [measures](docs/measures.md) |

## Known limitations

- **Depth is noisy.** MediaPipe estimates depth (z) from a single camera. Treat protrusion, and
  components that are mostly depth, as approximate.
- **The landmarks lean towards a typical face.** MediaPipe fits a learned face model, so it
  can smooth over unusual lip shapes and small asymmetries.
- **The inner lip can be hidden.** Teeth, tongue and shadow blur the inner contour, so very
  small openings are uncertain. "Closed" is an aperture below about 0.02, not exactly 0.
- **Covered mouths aren't detected.** With a hand, food or a microphone in front of the mouth,
  MediaPipe still returns plausible lips, and nothing flags them.
- **Every speaker needs their own clips**, including speakers held out of the PCA.
- **Tuned at 25 fps.** The smoothing window and gap limit are in frames.

## Where it fits

```
lipshape  ──►  kmsav-pipeline  ──►  research
(measuring     (dataset: filters,     (models, statistics,
 tool)          alignment, splits)     figures, report)
```

Dependencies only flow this way.

## Development

```bash
pip install -e ".[dev]"      # add ,viz for the figure scripts
ruff check . && ruff format --check . && pytest
```

## Licence

MIT. See [LICENSE](LICENSE).
