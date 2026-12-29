# Pipeline (issue #10)

`Pipeline` chains every step, from video to features, using one config dict.

## Fit once, then run

A `ShapeSpace` alone isn't enough to process a clip. Alignment needs the speaker's reference
shape and normalisation needs their mean lip shape, and neither can be worked out reliably from
the clip itself. So `fit` computes all three, and `space.npz` holds them together with the config.

```python
pipe = Pipeline(config).fit(landmarks_by_speaker, train_speakers=[...])
pipe.save("space.npz")

pipe = Pipeline.load("space.npz")
features = pipe.run("clip.mp4", speaker="S01")  # or an .npz from `lipshape extract`
pipe.add_speaker("S99", [seq1, seq2, ...])  # new speaker; the PCA doesn't change
```

- **Hold out test speakers** with `train_speakers`. They get their own reference and mean, but
  don't affect the PCA.
- **An unknown speaker is an error**, not a silent fallback. Add them with several clips: about 5
  clips or 700 good frames ([normalisation.md](normalisation.md)).
- Fitting only uses frames that pass the quality checks.

### Command line

```bash
lipshape fit clips.csv -o space.npz [--config config.json]
lipshape run input.mp4 --space space.npz --speaker S01 -o features.npz
```

`clips.csv` columns:

| Column | |
| --- | --- |
| `speaker` | Required. |
| `landmarks` or `video` | One is required. `landmarks` (`.npz`) is used if both are given, and is much faster. |
| `split` | Optional. If present, only speakers marked `train` shape the PCA. A speaker can't be in two splits. |

Paths are relative to where you run the command. To process many clips, load the pipeline once
in Python and call `run` in a loop.

## Config

Give any part of this; the rest keeps its default. Unknown names are an error.

```python
{
    "quality": {"max_yaw": 30.0, "max_pitch": 25.0, "max_roll": 20.0, "max_spike": 0.05},
    "normalise": {"divide_std": False},
    "shape_space": {"n_components": 12, "variance": None, "whiten": False},
    "smoothing": {
        "enabled": True,
        "window": 5,
        "polyorder": 2,
        "velocity_polyorder": 3,
        "max_gap": 3,
    },
}
```

Two defaults differ from the individual functions:

- **`n_components` is 12**, not "enough for 95%". The number of features then stays the same when
  the data changes. 12 explain 98.8% on unseen KMSAV speakers. Setting `variance` replaces it.
- **`velocity_polyorder` is 3**, because 2 loses about half of a 4 Hz movement
  ([measures.md](measures.md)).

## Flagged frames

| Flag | What `run` does |
| --- | --- |
| `no_face`, `tracking_jump` | Treated as a gap. Up to `max_gap` frames are interpolated; longer gaps are NaN. A one-frame glitch therefore can't spread to its neighbours through smoothing. |
| `pose` | Values are kept but flagged. |

- `valid`: there is a value (including interpolated ones).
- `good`: the frame passed every check. **Use this for analysis.**

## Output

`Features.save` writes a compressed `.npz` without pickle; read it with `Features.load` or plain
`np.load`. T is frames and K is components.

| Key | Shape | |
| --- | --- | --- |
| `coords`, `coords_velocity` | (T, K) | Shape-space coordinates; velocity per second |
| `measures`, `measures_velocity` | (T, 4) | Columns in `measure_names`; inter-ocular units |
| `valid`, `interpolated` | (T,) | See above |
| `no_face`, `pose`, `tracking_jump` | (T,) | True where the check failed |
| `head_angles` | (T, 3) | Yaw, pitch, roll in degrees |
| `timestamps_ms`, `fps` | (T,), scalar | Frame times |
| `meta_json` | | Speaker, source, config, lipshape version, `shape_space_id`, `speaker_in_shape_space` |

- Coordinates from two files are comparable only if their `shape_space_id` matches.
- The coordinates are speaker-normalised. The measures aren't: compare them within a speaker.

## Checks

- Tests compare `run` with calling every step by hand.
- KMSAV pilot: fitted on 22 speakers with 6 held out, then run on all 1,552 clips from speakers
  with at least 5. 70% of frames are `good` and 92% are `valid`. 157 clips have no good frame at all.
- A video and its saved landmarks give identical features.
- MediaPipe 1.4.0 and 1.5.0 gave identical features on the clip tested.
