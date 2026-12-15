# Landmark extraction

Step 1 of lipshape: video → MediaPipe face landmarks, saved as a `LandmarkSequence` (`.npz`).
Later steps (alignment, normalisation, PCA) read these files and never touch pixels again.

## Quick start

```bash
lipshape download-model                                  # once; cached in ~/.cache/lipshape
lipshape extract clip.mp4 -o clip.npz --speaker spk01    # video -> landmarks
lipshape overlay clip.mp4 clip.npz -o clip_overlay.mp4   # draw landmarks to check tracking
```

`lipshape overlay` options:

- `--zoom`: 3x zoom on the mouth, to make small lip-tracking errors visible
- `--all-points`: also draw all 478 points

From Python:

```python
from lipshape.extract import extract
from lipshape import LandmarkSequence

seq = extract("clip.mp4", speaker="spk01")
seq.save("clip.npz")
seq = LandmarkSequence.load("clip.npz")
print(len(seq), seq.n_valid, seq.fps)
```

## What `extract` does

1. **Reads the video** (`lipshape.video.read_video`): RGB frames with integer millisecond
   timestamps. Timestamps come from the container where possible and fall back to
   `frame_index * 1000 / fps`. They are always strictly increasing.
2. **Checks the frame rate.** If frame intervals are irregular, it raises a
   `VariableFrameRateWarning` and sets `meta["variable_frame_rate"] = True`. The real
   timestamps are kept either way.
3. **Runs MediaPipe Face Landmarker** (Tasks API, VIDEO mode, `num_faces=1`) with
   blendshapes and facial transformation matrices turned on.
4. **Converts to pixels:** `x * width`, `y * height`, `z * width`. See
   [conventions.md](conventions.md).
5. **Keeps every frame.** A frame with no face gets `valid=False` and NaN points, pose and
   blendshapes. It is never dropped, so frame `t` always lines up with the video and its
   audio.

## Output

One `.npz` per video. See [conventions.md](conventions.md) for the full format.

| Field | Shape | Notes |
| --- | --- | --- |
| `points` | (T, 478, 3) | pixels; NaN where `valid` is False |
| `timestamps_ms` | (T,) | int64, strictly increasing |
| `valid` | (T,) | True where a face was detected |
| `head_pose` | (T, 4, 4) | MediaPipe facial transformation matrix |
| `blendshapes` | (T, 52) | MediaPipe blendshape scores |
| `meta` | dict | `source`, `speaker`, `width`, `height`, `variable_frame_rate`, `model`, `lipshape_version` |

## The model file

- `face_landmarker.task` (float16) is downloaded from Google's MediaPipe model storage the
  first time it is needed.
- It is cached in `$LIPSHAPE_CACHE`, else `$XDG_CACHE_HOME/lipshape`, else
  `~/.cache/lipshape`. This is outside the repo, so it is never committed (`*.task` is also
  in `.gitignore`).
- Pass `--model path/to/face_landmarker.task` to use a specific copy.

## Pilot check (issue #3)

Run on 3 KMSAV clips from 3 speakers in different domains. Clips are kept in `data/pilot/`,
which is not committed.

| Clip | Speaker | Domain | Length | Frames | With face |
| --- | --- | --- | --- | --- | --- |
| `spk1_54ULzusB3zU_000024` | spk1 | science lecture | 7.96 s | _TODO_ | _TODO_ |
| `spk2_5lX4UInJwBU_000043` | spk2 | beauty | 3.76 s | _TODO_ | _TODO_ |
| `spk3_qDBBFRFB3-0_000384` | spk3 | mukbang | 3.40 s | _TODO_ | _TODO_ |

To reproduce:

```bash
mkdir -p data/pilot/out
for f in data/pilot/*.mp4; do
  name=$(basename "$f" .mp4)
  lipshape extract "$f" -o "data/pilot/out/$name.npz" --speaker "${name%%_*}"
  lipshape overlay "$f" "data/pilot/out/$name.npz" -o "data/pilot/out/${name}_overlay.mp4" --zoom
done
```

**Result:** in all three overlays, the outer (orange) and inner (cyan) lip contours follow
the lips through speech. The rigid reference points (green) stay fixed on the forehead,
nose bridge and eye corners in the full-face overlay.

### How to check an overlay

| Check | What good looks like |
| --- | --- |
| Lip contours | Stay on the lip edges while the speaker talks |
| Closures (ㅁ, ㅂ, ㅍ) | The inner contour collapses to a line |
| Wide opening | The inner contour reaches the lips, not the teeth |
| Rigid points | Don't move while the mouth moves (full-face overlay) |
| "NO FACE" frames | Only where the face really is hidden |

## Known limits

- **Depth (z) is noisy,** so protrusion is approximate.
- **The inner lip can be hidden** by the teeth or tongue during wide openings.
- **MediaPipe's face prior** may slightly smooth out extreme mouth shapes.
- **The temple points** (21, 251) sit on the face outline and jitter. They were dropped from
  `RIGID` in the rigid-alignment issue; see [alignment.md](alignment.md).
- **Only the first face is tracked** (`num_faces=1`). Clips with several faces need cropping
  first.

## Next

- Quality flags: find frames with no face, extreme head pose or tracking jumps. Done, see
  [quality.md](quality.md).
- Rigid alignment: remove head pose using the `RIGID` points. Done, see
  [alignment.md](alignment.md).