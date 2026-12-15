import numpy as np
import pytest

from lipshape import LandmarkSequence
from lipshape.align import CANONICAL_RIGID, align, reference_shape
from lipshape.indices import (
    EYE_OUTER_LEFT,
    EYE_OUTER_RIGHT,
    LIPS_ALL,
    LOWER_LIP_INNER,
    RIGID,
    UPPER_LIP_INNER,
)
from lipshape.normalise import (
    NotFittedError,
    SpeakerNormaliser,
    UnknownSpeakerError,
    inter_ocular_distance,
    lip_shapes,
    scale_to_iod,
)

LIPS = list(LIPS_ALL)


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def speaker_face(seed, size):
    """A face whose rigid points are the canonical face at `size` px per unit, with
    speaker-specific lips."""
    rng = np.random.default_rng(seed)
    face = rng.normal(scale=3 * size, size=(478, 3))
    face[list(RIGID)] = size * CANONICAL_RIGID
    face[LIPS] = size * (rng.normal(scale=1, size=(len(LIPS), 3)) + (0, 4.5, -5))
    return face


def clip(face, size, rng, n=30, amplitude=1.0, speaker="s"):
    """Lips move randomly around `face`'s lips, head pose random, landmarks in pixels."""
    frames = []
    for _ in range(n):
        f = face.copy()
        f[LIPS] += size * amplitude * rng.normal(scale=0.3, size=(len(LIPS), 3))
        pose = rng.uniform(0.5, 2) * f @ random_rotation(rng).T + rng.uniform(-100, 100, 3)
        frames.append(pose)
    return LandmarkSequence(
        points=np.array(frames),
        fps=25.0,
        timestamps_ms=np.arange(n) * 40,
        valid=np.ones(n, bool),
        meta={"speaker": speaker},
    )


def speakers(n_speakers=3, n_clips=3, seed=0):
    """Aligned clips per speaker, each speaker with their own face, size and amplitude."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in range(n_speakers):
        size = 5 + 5 * k
        face = speaker_face(k, size)
        seqs = [clip(face, size, rng, amplitude=1 + k, speaker=f"spk{k}") for _ in range(n_clips)]
        ref = reference_shape(seqs)
        out[f"spk{k}"] = [align(s, ref) for s in seqs]
    return out


# Scaling


def test_scale_to_iod_puts_eye_corners_one_apart():
    seq = speakers(1, 1)["spk0"][0]
    scaled = scale_to_iod(seq)
    eyes = scaled.points[:, EYE_OUTER_LEFT] - scaled.points[:, EYE_OUTER_RIGHT]
    np.testing.assert_allclose(np.linalg.norm(eyes, axis=1), 1, atol=1e-4)
    assert scaled.meta["iod_px"] == pytest.approx(inter_ocular_distance(seq), rel=1e-6)
    assert scale_to_iod(scaled) is scaled  # idempotent
    assert "iod_px" not in seq.meta  # input unchanged


def test_scaling_removes_face_size():
    # Same face at two sizes and different poses: same lip shapes after scaling.
    rng = np.random.default_rng(0)
    shapes = []
    for size in (4, 13):
        face = speaker_face(0, size)
        seq = clip(face, size, rng, amplitude=0)
        shapes.append(lip_shapes(align(seq)))
    np.testing.assert_allclose(shapes[0], shapes[1], atol=1e-4)


def test_unaligned_sequence_is_refused():
    seq = clip(speaker_face(0, 5), 5, np.random.default_rng(0))
    with pytest.raises(ValueError, match="not aligned"):
        lip_shapes(seq)


# SpeakerNormaliser


@pytest.mark.parametrize("divide_std", [False, True])
def test_each_speakers_mean_lip_shape_is_zero(divide_std):
    data = speakers()
    norm = SpeakerNormaliser(divide_std=divide_std).fit(data)
    for seqs in data.values():
        out = np.concatenate([norm.transform(s) for s in seqs])
        assert out.shape[1:] == (40, 3)
        np.testing.assert_allclose(out.mean(axis=0), 0, atol=1e-9)
        spread = np.sqrt((out**2).sum(axis=-1).mean())
        raw = np.concatenate([lip_shapes(s) for s in seqs])
        raw_spread = np.sqrt(((raw - raw.mean(0)) ** 2).sum(axis=-1).mean())
        assert spread == pytest.approx(1 if divide_std else raw_spread)


def test_speaker_differences_are_removed():
    data = speakers()
    raw = {s: np.concatenate([lip_shapes(q) for q in seqs]).mean(0) for s, seqs in data.items()}
    assert np.abs(raw["spk0"] - raw["spk1"]).max() > 0.1  # speakers differ before
    norm = SpeakerNormaliser().fit(data)
    np.testing.assert_allclose(norm.mean_shape("spk1"), raw["spk1"], atol=1e-12)


def test_lip_movement_is_unchanged_without_std():
    data = speakers()
    norm = SpeakerNormaliser().fit(data)
    seq = data["spk2"][0]
    raw = lip_shapes(seq)
    out = norm.transform(seq)
    # Subtracting a constant keeps every frame-to-frame change.
    np.testing.assert_allclose(np.diff(out, axis=0), np.diff(raw, axis=0), atol=1e-12)
    opening = out[:, LIPS.index(LOWER_LIP_INNER), 1] - out[:, LIPS.index(UPPER_LIP_INNER), 1]
    raw_opening = raw[:, LIPS.index(LOWER_LIP_INNER), 1] - raw[:, LIPS.index(UPPER_LIP_INNER), 1]
    np.testing.assert_allclose(opening - opening.mean(), raw_opening - raw_opening.mean())


@pytest.mark.parametrize("divide_std", [False, True])
def test_inverse_transform(divide_std):
    data = speakers()
    norm = SpeakerNormaliser(divide_std=divide_std).fit(data)
    seq = data["spk1"][1]
    back = norm.inverse_transform(norm.transform(seq), "spk1")
    np.testing.assert_allclose(back, lip_shapes(seq), atol=1e-12)


def test_frame_masks_and_invalid_frames():
    data = speakers(n_speakers=1, n_clips=2)
    seqs = data["spk0"]
    first_half = [np.arange(30) < 15, np.zeros(30, bool)]
    norm = SpeakerNormaliser().fit(data, frames={"spk0": first_half})
    assert norm.n_frames("spk0") == 15
    np.testing.assert_allclose(norm.mean_shape("spk0"), lip_shapes(seqs[0])[:15].mean(0))

    seq = seqs[0]
    seq.valid[3] = False
    seq.points[3] = np.nan
    assert np.isnan(norm.transform(seq)[3]).all()
    assert np.isfinite(norm.transform(seq)[[2, 4]]).all()


def test_speaker_defaults_to_meta_and_can_be_overridden():
    data = speakers()
    norm = SpeakerNormaliser().fit(data)
    seq = data["spk0"][0]
    np.testing.assert_array_equal(norm.transform(seq), norm.transform(seq, "spk0"))
    assert not np.allclose(norm.transform(seq), norm.transform(seq, "spk1"))


def test_unfitted_speaker_gives_a_clear_error():
    data = speakers()
    norm = SpeakerNormaliser().fit(data)
    with pytest.raises(UnknownSpeakerError, match="'nobody' was not fitted.*3 fitted: spk0"):
        norm.transform(data["spk0"][0], "nobody")
    with pytest.raises(UnknownSpeakerError):
        norm.mean_shape("nobody")


def test_unfitted_normaliser_gives_a_clear_error(tmp_path):
    norm = SpeakerNormaliser()
    seq = speakers(1, 1)["spk0"][0]
    with pytest.raises(NotFittedError):
        norm.transform(seq)
    with pytest.raises(NotFittedError):
        norm.save(tmp_path / "x.npz")


def test_missing_speaker_id():
    data = speakers(1, 1)
    norm = SpeakerNormaliser().fit(data)
    seq = data["spk0"][0]
    seq.meta["speaker"] = None
    with pytest.raises(ValueError, match="no speaker"):
        norm.transform(seq)


@pytest.mark.parametrize("divide_std", [False, True])
def test_save_load_round_trip(tmp_path, divide_std):
    data = speakers()
    norm = SpeakerNormaliser(divide_std=divide_std).fit(data)
    path = norm.save(tmp_path / "speakers")
    assert path.suffix == ".npz"
    loaded = SpeakerNormaliser.load(path)
    assert loaded.speakers == norm.speakers == ["spk0", "spk1", "spk2"]
    assert loaded.divide_std is divide_std
    for s in norm.speakers:
        assert loaded.n_frames(s) == norm.n_frames(s) == 90
        seq = data[s][0]
        np.testing.assert_array_equal(loaded.transform(seq), norm.transform(seq))


def test_load_rejects_other_format_versions(tmp_path):
    path = SpeakerNormaliser().fit(speakers(1, 1)).save(tmp_path / "s.npz")
    with np.load(path) as d:
        arrays = dict(d)
    arrays["format_version"] = np.array(99)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="format version 99"):
        SpeakerNormaliser.load(path)


def test_refit_replaces_previous_speakers():
    norm = SpeakerNormaliser().fit(speakers(3))
    norm.fit({"spk0": speakers(1)["spk0"]})
    assert norm.speakers == ["spk0"]


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"spk0": []},
        {"spk0": "not a list"},
    ],
)
def test_fit_rejects_bad_input(bad):
    with pytest.raises((ValueError, TypeError)):
        SpeakerNormaliser().fit(bad)


def test_fit_rejects_a_single_sequence_instead_of_a_list():
    seq = speakers(1, 1)["spk0"][0]
    with pytest.raises(TypeError, match="list of sequences"):
        SpeakerNormaliser().fit({"spk0": seq})


def test_std_of_motionless_lips_is_refused():
    data = speakers(1, 1)
    one_frame = np.arange(30) == 0
    with pytest.raises(ValueError, match="never move"):
        SpeakerNormaliser(divide_std=True).fit(data, frames={"spk0": [one_frame]})
    SpeakerNormaliser().fit(data, frames={"spk0": [one_frame]})  # fine without std


def test_masks_must_match():
    data = speakers(1, 2)
    with pytest.raises(ValueError, match="frame masks"):
        SpeakerNormaliser().fit(data, frames={"spk0": [np.ones(30, bool)]})
    with pytest.raises(ValueError, match="mask must be"):
        SpeakerNormaliser().fit(data, frames={"spk0": [np.ones(5, bool)] * 2})
