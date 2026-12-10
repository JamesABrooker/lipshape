# Issue #1 notes: package scaffold

These notes cover what Issue #1 added, what you need on your own machine versus what lives
in git, how to run everything by hand, and what to do next.

## What was added, step by step

1. **`src/lipshape/__init__.py`** sets `__version__ = "0.1.0.dev0"`. The src layout means
   tests run against the installed package, not loose files in the repo root.
2. **`pyproject.toml`** uses setuptools, needs Python 3.10 or newer, and reads the version
   from `__init__.py` so it is only written in one place.
   - Core deps: numpy, scipy, scikit-learn, mediapipe, opencv-python.
   - Extras: `[viz]` adds matplotlib, `[dev]` adds pytest and ruff.
   - Ruff settings (line length 100, Python 3.10 target, import sorting) are in here too.
3. **`LICENSE`** is MIT, copyright 2026 James Brooker.
4. **`.gitignore`** blocks `data/`, `*.mp4`, `*.npz`, `*.task` (MediaPipe model files) and
   `.ipynb_checkpoints/`, plus the usual Python build and cache folders. This enforces the
   "no data in git" rule.
5. **`README.md`** has the description, "Status: in progress", and the three-repo diagram
   (`lipshape -> kmsav-pipeline -> research`).
6. **`.github/workflows/ci.yml`** runs on every push and pull request on Python 3.12:
   install with `pip install -e ".[dev]"`, then `ruff check`, `ruff format --check`, `pytest`.
7. **`tests/test_package.py`** is one smoke test that imports the package and checks the
   version. Without at least one test, pytest exits with code 5 and CI would fail.

## Installed locally vs committed

| Lives on your machine only (never commit) | Committed to git |
| --- | --- |
| The virtual environment (`.venv/`) | Source code in `src/lipshape/` |
| Installed packages (mediapipe, opencv, etc.) | `pyproject.toml` (the list of deps, not the deps) |
| MediaPipe model files (`*.task`), downloaded when Issue #3 lands | Tests in `tests/` |
| Videos (`*.mp4`) and anything under `data/` | `README.md`, `LICENSE`, `.gitignore` |
| Outputs such as landmark arrays (`*.npz`) | CI workflow in `.github/workflows/` |
| Caches (`__pycache__/`, `.pytest_cache/`, `.ruff_cache/`) | These notes in `docs/` |

What you need installed yourself:

- **Python 3.10 or newer.** CI uses 3.12. 3.13 was also checked and works with the current
  mediapipe release (1.3.0).
- **git**.
- Everything else comes from `pip install -e ".[dev]"`. On Linux, opencv-python may need
  system OpenGL libraries (`sudo apt install libgl1 libglib2.0-0`) if `import cv2` fails.
  macOS and Windows normally need nothing extra.

## Running it manually

From the repo root:

```bash
# 1. Make and activate a fresh virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. Install the package in editable mode with dev tools (add ,viz for matplotlib)
python -m pip install --upgrade pip
pip install -e ".[dev]"

# 3. Check the install
python -c "import lipshape, mediapipe, cv2, sklearn; print(lipshape.__version__)"
# expected: 0.1.0.dev0

# 4. Run the same checks as CI
ruff check .
ruff format --check .              # use `ruff format .` to fix formatting
pytest -q
```

"Editable" means changes you make under `src/lipshape/` take effect without reinstalling.
You only need to reinstall if you change `pyproject.toml`.

## Verified so far

- `pip install -e ".[dev]"` in a fresh venv (Python 3.13) succeeded.
- `ruff check`, `ruff format --check` and `pytest` all pass (1 test).
- `import lipshape, mediapipe, cv2, sklearn` works.
- CI result on GitHub: see the checks on the pull request.

## What to do next

1. **Review and merge the PR**, then tick off Issue #1 (the PR closes it automatically).
2. **Optional repo settings on GitHub:** protect `main` so CI must pass before merging.
3. **Issue #2, data types and landmark indices.** Define the frame/clip containers and the
   MediaPipe index sets (lip outer/inner ring, jaw, nose, and the rigid points for alignment:
   forehead, nose bridge, eye corners).
4. **Issue #3, video reading and landmark extraction.** This is where the MediaPipe Face
   Landmarker model (`face_landmarker.task`) first gets downloaded. Keep it out of git
   (already ignored) and add a small download helper or a documented URL instead.
5. **Small test fixtures:** for later issues, prefer synthetic landmark arrays generated in
   tests over real video, so CI never needs data.
6. **When Issue #10 is done**, tag `v0.1.0` as planned in the project notes.
