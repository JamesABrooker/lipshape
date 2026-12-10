# lipshape

A measuring tool that turns talking-face video into a compact, low-dimensional lip shape
vector per frame, with head pose and speaker differences removed.

**Status: in progress.** The package is being scaffolded; nothing below is usable yet.

## What it does (planned)

1. Video → MediaPipe 3D face landmarks (478 points)
2. Keep the lip points, plus jaw and nose reference points
3. Remove head pose with a similarity alignment on rigid (non-lip) points
4. Scale by inter-ocular distance
5. Subtract each speaker's mean lip shape
6. PCA → ~8–12 dimensions
7. Savitzky–Golay smoothing
8. Interpretable measures: aperture, width, jaw opening, protrusion

It is not tied to any dataset, so it can be reused for evaluating generated talking-face video.

## Where it fits

Dependencies flow one way:

```
lipshape  ──►  kmsav-pipeline  ──►  research
(measuring     (dataset: filters,     (models, statistics,
 tool)          alignment, splits)     figures, report)
```

- **lipshape** (this repo, public): video → normalised lip shape vector.
- **kmsav-pipeline**: builds frozen dataset versions using lipshape.
- **research**: reads dataset files only and never imports pipeline code.

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"          # add ,viz for matplotlib
```

Requires Python 3.10 or newer.

## Development

```bash
ruff check .
ruff format --check .
pytest
```

## Licence

MIT. See [LICENSE](LICENSE).
