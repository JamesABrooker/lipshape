import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest

from lipshape import (
    Features,
    LandmarkSequence,
    Pipeline,
    ShapeSpace,
    SpeakerNormaliser,
    align,
    compute_measures,
    quality_flags,
    reference_shape,
)
from lipshape.align import CANONICAL_RIGID
from lipshape.cli import main
from lipshape.indices import LIPS_ALL, RIGID
from lipshape.measures import interpolate_gaps, smooth
from lipshape.normalise import NotFittedError, UnknownSpeakerError
from lipshape.pipeline import DEFAULT_CONFIG, make_config

SMALL = {"shape_space": {"n_components": 3}}
ARRAYS = ("coords", "coords_velocity", "measures", "measures_velocity", "valid", "interpolated",
          "no_face", "pose", "tracking_jump", "head_angles", "timestamps_ms")  # fmt: skip


def make_seq(speaker=0, seed=0, t=60, invalid=(), spikes=(), turned=(), name=None):
    """A frontal face with smoothly moving lips; each speaker has their own lip shape."""
    face = np.random.default_rng(99).normal(scale=30, size=(478, 3))
    face[list(RIGID)] = 10 * CANONICAL_RIGID
    lips = list(LIPS_ALL)
    face[lips] = [0, 50, -50] + np.random.default_rng(speaker).normal(scale=8, size=(40, 3))
    modes = np.random.default_rng(7).normal(scale=2, size=(5, 40, 3))
    rng = np.random.default_rng(1000 * speaker + seed)
    phase = rng.uniform(0, 6, 5)
    w = np.sin(np.arange(t)[:, None] * [0.2, 0.3, 0.15, 0.25, 0.1] + phase)
    points = np.repeat(face[None], t, axis=0)
    points[:, lips] += np.einsum("tk,kpc->tpc", w, modes)
    for i in spikes:
        points[i, lips] += 25
    points += [100, 100, 0]
    pose = np.repeat(np.eye(4)[None], t, axis=0)
    for i in turned:
        pose[i, 0, 0] = pose[i, 2, 2] = np.cos(1)
        pose[i, 0, 2], pose[i, 2, 0] = np.sin(1), -np.sin(1)
    valid = np.ones(t, bool)
    valid[list(invalid)] = False
    points[~valid], pose[~valid] = np.nan, np.nan
    meta = {"speaker": name, "source": f"{name}.mp4"}
    return LandmarkSequence(points, 25.0, np.arange(t) * 40, valid, head_pose=pose, meta=meta)


@pytest.fixture
def clips():
    return {f"S{s}": [make_seq(s, i, name=f"S{s}") for i in range(3)] for s in range(4)}


@pytest.fixture
def pipe(clips):
    return Pipeline(SMALL).fit(clips, train_speakers=["S0", "S1", "S2"])


def assert_same(a, b):
    for name in ARRAYS:
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
    assert (a.fps, a.meta) == (b.fps, b.meta)


# Config


def test_config_defaults_are_filled_in_and_not_shared():
    config = make_config({"smoothing": {"window": 7}})
    assert config["smoothing"]["window"] == 7
    assert config["smoothing"]["max_gap"] == DEFAULT_CONFIG["smoothing"]["max_gap"] == 3
    assert DEFAULT_CONFIG["smoothing"]["window"] == 5


def test_variance_replaces_default_component_count(clips):
    pipe = Pipeline({"shape_space": {"variance": 0.8}}).fit(clips)
    assert pipe.space.explained_variance_ratio_.sum() >= 0.8
    assert pipe.space.n_components_ < 12


@pytest.mark.parametrize(
    "config",
    [
        {"smooth": {}},
        {"smoothing": {"windw": 5}},
        {"smoothing": 5},
        {"smoothing": {"window": 4}},
        {"smoothing": {"velocity_polyorder": 5}},
        {"smoothing": {"max_gap": -1}},
        {"quality": {"max_yaw": 0}},
        {"shape_space": {"variance": 0.9, "n_components": 5}},
    ],
)
def test_bad_config_fails_before_fitting(config):
    with pytest.raises(ValueError):
        Pipeline(config)


# Running


@pytest.mark.parametrize("smoothing", [True, False])
def test_matches_calling_each_step_by_hand(clips, smoothing):
    pipe = Pipeline({**SMALL, "smoothing": {"enabled": smoothing}}).fit(clips, ["S0", "S1", "S2"])
    good = {s: [~quality_flags(q).any for q in v] for s, v in clips.items()}
    refs = {s: reference_shape(v, good[s]) for s, v in clips.items()}
    aligned = {s: [align(q, refs[s]) for q in v] for s, v in clips.items()}
    norm = SpeakerNormaliser().fit(aligned, good)
    train = ["S0", "S1", "S2"]
    shapes = [norm.transform(q, s)[g] for s in train for q, g in zip(aligned[s], good[s])]  # noqa: B905
    space = ShapeSpace(n_components=3).fit(np.concatenate(shapes), train)

    seq = make_seq(3, 9, invalid=[20, 21], turned=[40])
    f = pipe.run(seq, "S3")
    a = align(seq, refs["S3"])
    m = compute_measures(a, velocity_polyorder=3, smoothing=smoothing)
    z, valid, _ = interpolate_gaps(space.transform(norm.transform(a, "S3")), seq.valid,
                                   seq.timestamps_ms, 3)  # fmt: skip
    vel = smooth(z, valid, 25.0, *((5, 3) if smoothing else (3, 1)), deriv=1)
    np.testing.assert_allclose(f.coords, smooth(z, valid, 25.0) if smoothing else z, atol=1e-9)
    np.testing.assert_allclose(f.coords_velocity, vel, atol=1e-9)
    np.testing.assert_allclose(f.measures, m.values, atol=1e-9)
    np.testing.assert_allclose(f.measures_velocity, m.velocity, atol=1e-9)
    np.testing.assert_array_equal(f.valid, valid)


def test_spike_is_interpolated_and_does_not_spread(pipe):
    clean = pipe.run(make_seq(0, 5), "S0")
    spiked = pipe.run(make_seq(0, 5, spikes=[30]), "S0")
    assert spiked.tracking_jump.nonzero()[0].tolist() == [30]
    assert spiked.interpolated[30] and not spiked.good[30]
    limit = 0.05 * np.nanstd(clean.coords)
    assert np.abs(spiked.coords - clean.coords).max() < limit


def test_turned_frames_keep_values_but_are_flagged(pipe):
    f = pipe.run(make_seq(0, 5, turned=[10, 11]), "S0")
    assert f.pose.nonzero()[0].tolist() == [10, 11]
    assert f.valid[10] and np.isfinite(f.coords[10]).all()
    assert not f.good[10] and f.good[12]


def test_long_gap_stays_nan_and_short_gap_is_filled(pipe):
    f = pipe.run(make_seq(0, 5, invalid=[10, 11, *range(30, 36)]), "S0")
    assert f.interpolated.nonzero()[0].tolist() == [10, 11]
    assert not f.valid[30:36].any()
    assert np.isnan(f.coords[30:36]).all() and np.isnan(f.measures[30:36]).all()
    np.testing.assert_array_equal(f.valid, np.isfinite(f.coords).all(axis=1))
    np.testing.assert_array_equal(f.valid, np.isfinite(f.measures).all(axis=1))


@pytest.mark.parametrize("t", [0, 1, 2, 4])
def test_very_short_clips(pipe, t):
    f = pipe.run(make_seq(0, 5, t=t), "S0")
    assert len(f) == t and f.coords.shape == (t, 3)


def test_clip_without_a_face(pipe):
    f = pipe.run(make_seq(0, 5, t=10, invalid=range(10)), "S0")
    assert not f.valid.any() and f.no_face.all() and np.isnan(f.coords).all()


def test_speaker_comes_from_landmarks_or_argument(pipe):
    assert pipe.run(make_seq(1, 5, name="S1")).meta["speaker"] == "S1"
    assert pipe.run(make_seq(1, 5, name="S1"), "S2").meta["speaker"] == "S2"
    with pytest.raises(ValueError, match="no speaker"):
        pipe.run(make_seq(1, 5))


def test_input_is_not_changed(pipe):
    seq = make_seq(0, 5, spikes=[30])
    before = seq.points.copy()
    pipe.run(seq, "S0")
    np.testing.assert_array_equal(seq.points, before)
    assert seq.valid.all()


def test_aligned_landmarks_are_refused(pipe):
    with pytest.raises(ValueError, match="already aligned"):
        pipe.run(align(make_seq(0, 5)), "S0")


# Speakers


def test_held_out_speakers_dont_shape_the_space(clips, pipe):
    assert pipe.space.speakers_ == ["S0", "S1", "S2"] and pipe.speakers == ["S0", "S1", "S2", "S3"]
    assert not pipe.run(make_seq(3, 5), "S3").meta["speaker_in_shape_space"]
    without = Pipeline(SMALL).fit({s: clips[s] for s in ["S0", "S1", "S2"]})
    assert without.shape_space_id == pipe.shape_space_id


def test_unknown_speaker_fails_before_extracting(pipe):
    with pytest.raises(UnknownSpeakerError, match="add_speaker"):
        pipe.run("does-not-exist.mp4", "S9")


def test_add_speaker_matches_fitting_with_them(clips, pipe):
    added = Pipeline(SMALL).fit({s: clips[s] for s in ["S0", "S1", "S2"]})
    added.add_speaker("S3", clips["S3"])
    assert_same(added.run(make_seq(3, 5), "S3"), pipe.run(make_seq(3, 5), "S3"))
    with pytest.raises(ValueError, match="already"):
        added.add_speaker("S3", clips["S3"])


def test_fit_errors(clips):
    with pytest.raises(ValueError, match="S9"):
        Pipeline(SMALL).fit(clips, ["S9"])
    with pytest.raises(TypeError):
        Pipeline(SMALL).fit(clips, "S0")
    with pytest.raises(ValueError, match="no frames"):
        Pipeline(SMALL).fit({**clips, "S4": [make_seq(4, t=5, invalid=range(5))]})
    with pytest.raises(NotFittedError):
        Pipeline().run(make_seq(0), "S0")


# Files


def test_save_and_load_give_identical_features(pipe, tmp_path):
    seq = make_seq(3, 5, invalid=[4], spikes=[30], turned=[50])
    f = pipe.run(seq, "S3")
    loaded = Pipeline.load(pipe.save(tmp_path / "space"))
    assert loaded.config == pipe.config
    assert_same(loaded.run(seq, "S3"), f)
    assert_same(Features.load(f.save(tmp_path / "features")), f)


def test_wrong_kind_of_file_is_explained(pipe, tmp_path):
    with pytest.raises(ValueError, match="lipshape fit"):
        Pipeline.load(pipe.space.save(tmp_path / "s.npz"))
    with pytest.raises(ValueError, match="not a saved Features"):
        Features.load(pipe.save(tmp_path / "p.npz"))


# Command line


@pytest.fixture
def clips_csv(clips, tmp_path):
    path = tmp_path / "clips.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["speaker", "landmarks", "split"])
        for s, seqs in clips.items():
            for i, q in enumerate(seqs):
                file = q.save(tmp_path / f"{s}_{i}.npz")
                w.writerow([s, file, "test" if s == "S3" else "train"])
    return path


def test_cli_fit_then_run(clips_csv, pipe, tmp_path, capsys):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(SMALL))
    space, out = tmp_path / "space.npz", tmp_path / "features.npz"
    assert main(["fit", str(clips_csv), "-o", str(space), "--config", str(config)]) == 0
    clip = str(tmp_path / "S3_0.npz")
    assert main(["run", clip, "--space", str(space), "--speaker", "S3", "-o", str(out)]) == 0
    assert "pass the quality checks" in capsys.readouterr().out
    assert_same(Features.load(out), pipe.run(clip, "S3"))


def test_cli_run_on_a_video(pipe, blank_video, tmp_path, monkeypatch):
    seen = {}

    def fake_extract(video, *, model, speaker):
        seen.update(video=str(video), speaker=speaker)
        return make_seq(0, 5, name=speaker)

    monkeypatch.setattr("lipshape.extract.extract", fake_extract)
    space, out = pipe.save(tmp_path / "space.npz"), tmp_path / "f.npz"
    args = ["run", str(blank_video), "--space", str(space), "--speaker", "S0", "-o", str(out)]
    assert main(args) == 0
    assert seen == {"video": str(blank_video), "speaker": "S0"}
    assert len(Features.load(out)) == 60


def test_cli_errors_are_one_line(pipe, clips_csv, tmp_path, capsys):
    space = str(pipe.save(tmp_path / "space.npz"))
    assert main(["run", "x.mp4", "--space", space, "--speaker", "S9", "-o", "f.npz"]) == 1
    err = capsys.readouterr().err
    assert "S9" in err and "Traceback" not in err

    clips_csv.write_text(clips_csv.read_text() + f"S3,{tmp_path / 'S3_0.npz'},train\n")
    assert main(["fit", str(clips_csv), "-o", space]) == 1
    assert "more than one split" in capsys.readouterr().err


def test_readme_example_runs(tmp_path, monkeypatch):
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    code = re.search(r"```python\n(.*?)```", readme, re.S).group(1)

    def fake_extract(video, *, speaker, model=None):
        return make_seq(int(speaker[1:]), seed=len(video) + ord(video[4]), name=speaker)

    monkeypatch.setattr("lipshape.extract.extract", fake_extract)
    monkeypatch.chdir(tmp_path)
    scope = {}
    # The synthetic lips only move in five ways, plus rounding, so 12 components still fit.
    exec(code, scope)
    assert scope["features"].coords.shape == (60, 12)
    assert Features.load("features.npz").meta["speaker"] == "S02"
