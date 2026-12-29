# Conventions

## Landmarks

- MediaPipe Face Landmarker, 478 points per frame: 468 face points + 10 iris points.
- Index sets and named points live in `lipshape/indices.py`.
- "Left" and "right" always mean the **subject's** left and right. In an unmirrored video, the subject's right appears on the left side of the image.

## Coordinates and units (`LandmarkSequence.points`)

- Shape `(T, 478, 3)`, `float32`.
- **Pixels**, with the origin at the top-left of the frame:
  - `x` = MediaPipe x × frame width (increases to the right)
  - `y` = MediaPipe y × frame height (increases downward)
  - `z` = MediaPipe z × frame width. MediaPipe gives z on roughly the same scale as x, with the head centre near 0; more negative means closer to the camera.
- Frame `width` and `height` are recorded in `meta`.
- Pixel coordinates keep x and y in the same units on non-square frames, which matters for alignment.
- `z` is noisy. Treat protrusion as approximate.
- After alignment (`lipshape.align`), points are still in pixels, but frontal, upright and centred on the rigid points: x right, y down, z away from the camera, in the reference's size. `meta["alignment"]` is present. See [alignment.md](alignment.md).
- After `scale_to_iod`, points are in inter-ocular units: the outer eye corners (33, 263) are 1 apart. `meta["iod_px"]` records the distance in pixels. `SpeakerNormaliser` then gives (T, 40, 3) lip shapes in these units, minus the speaker's mean. See [normalisation.md](normalisation.md).

## Time

- `fps`: frame rate of the source video.
- `timestamps_ms`: `int64` milliseconds from the start of the video, one per frame, strictly increasing. These are the timestamps passed to MediaPipe in VIDEO mode.

## `valid`

- `valid[t]` is `True` when MediaPipe detected exactly one face in frame `t` and its landmarks are usable.
- When `valid[t]` is `False`, `points[t]` is NaN, `head_pose[t]` and `blendshapes[t]` are NaN, and later stages must skip or interpolate that frame.
- Valid frames always have finite points (enforced when the object is created).
- Quality flags (extreme head pose, tracking jumps) are kept separate and do not change `valid`. See [quality.md](quality.md).

## Optional arrays

- `head_pose`: `(T, 4, 4)` MediaPipe facial transformation matrix, or `None` if not requested.
- `blendshapes`: `(T, 52)` MediaPipe blendshape scores in `[0, 1]`, or `None`.

## `meta`

A JSON-serialisable dict. Always contains:

- `source`: input video path or ID
- `speaker`: speaker ID, or `null`
- `lipshape_version`: version of lipshape that produced the file

The extractor also adds `width` and `height` (pixels).

## File format

`LandmarkSequence.save()` writes a compressed `.npz` with keys `format_version`, `points`, `fps`, `timestamps_ms`, `valid`, `meta_json`, and, if present, `head_pose` and `blendshapes`. Files are read with `allow_pickle=False`. Increase `FORMAT_VERSION` in `types.py` whenever the layout changes.

`Pipeline` and `Features` files are described in [pipeline.md](pipeline.md).
