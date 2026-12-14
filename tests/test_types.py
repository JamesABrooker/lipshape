import numpy as np
import pytest

import lipshape
from lipshape import LandmarkSequence


def make_seq(t=5, with_optional=True, rng=None):
    rng = rng or np.random.default_rng(0)
    points = rng.normal(size=(t, 478, 3)).astype(np.float32)
    valid = np.ones(t, dtype=bool)
    valid[1] = False
    points[1] = np.nan
    return LandmarkSequence(
        points=points,
        fps=25.0,
        timestamps_ms=np.arange(t) * 40,
        valid=valid,
        head_pose=rng.normal(size=(t, 4, 4)) if with_optional else None,
        blendshapes=rng.random(size=(t, 52)) if with_optional else None,
        meta={
            "source": "clip_001.mp4",
            "speaker": "spk01",
            "width": 1280,
            "height": 720,
        },
    )


@pytest.mark.parametrize("with_optional", [True, False])
def test_save_load_round_trip(tmp_path, with_optional):
    seq = make_seq(with_optional=with_optional)
    path = seq.save(tmp_path / "seq.npz")
    loaded = LandmarkSequence.load(path)

    np.testing.assert_array_equal(loaded.points, seq.points)  # NaNs compare equal
    np.testing.assert_array_equal(loaded.timestamps_ms, seq.timestamps_ms)
    np.testing.assert_array_equal(loaded.valid, seq.valid)
    assert loaded.fps == seq.fps
    assert loaded.meta == seq.meta
    if with_optional:
        np.testing.assert_array_equal(loaded.head_pose, seq.head_pose)
        np.testing.assert_array_equal(loaded.blendshapes, seq.blendshapes)
    else:
        assert loaded.head_pose is None and loaded.blendshapes is None


def test_dtypes_and_defaults():
    seq = make_seq()
    assert seq.points.dtype == np.float32
    assert seq.timestamps_ms.dtype == np.int64
    assert seq.valid.dtype == bool
    assert len(seq) == 5 and seq.n_valid == 4
    assert seq.meta["lipshape_version"] == lipshape.__version__


def test_save_adds_npz_suffix(tmp_path):
    assert make_seq().save(tmp_path / "seq").suffix == ".npz"


def test_empty_sequence(tmp_path):
    seq = LandmarkSequence(np.zeros((0, 478, 3)), 25, np.zeros(0), np.zeros(0, bool))
    loaded = LandmarkSequence.load(seq.save(tmp_path / "empty.npz"))
    assert len(loaded) == 0


@pytest.mark.parametrize(
    "change",
    [
        {"points": np.zeros((5, 468, 3))},
        {"valid": np.ones(4, dtype=bool)},
        {"timestamps_ms": np.zeros(5)},
        {"fps": 0},
        {"head_pose": np.zeros((5, 3, 3))},
        {"blendshapes": np.zeros((5, 50))},
        {"meta": {"bad": object()}},
    ],
)
def test_rejects_bad_input(change):
    seq = make_seq()
    kwargs = {
        "points": seq.points,
        "fps": seq.fps,
        "timestamps_ms": seq.timestamps_ms,
        "valid": seq.valid,
        "head_pose": seq.head_pose,
        "blendshapes": seq.blendshapes,
        "meta": seq.meta,
    }
    kwargs.update(change)
    with pytest.raises(ValueError):
        LandmarkSequence(**kwargs)


def test_rejects_nan_in_valid_frame():
    seq = make_seq()
    seq.points[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        LandmarkSequence(seq.points, seq.fps, seq.timestamps_ms, seq.valid)
