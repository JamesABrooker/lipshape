import numpy as np
import pytest

from lipshape import LandmarkSequence
from lipshape.align import CANONICAL_RIGID, align, reference_shape, similarity_transform
from lipshape.indices import (
    EYE_OUTER_LEFT,
    EYE_OUTER_RIGHT,
    LIPS_ALL,
    LOWER_LIP_INNER,
    LOWER_LIP_OUTER,
    RIGID,
)

# A frontal face in the pixel axes (x right, y down, z away from the camera), with
# rigid points from MediaPipe's canonical face at 10 px per unit.
SCALE = 10.0
EYE_DISTANCE = SCALE * np.linalg.norm(CANONICAL_RIGID[-1] - CANONICAL_RIGID[6])
LOWER_LIP = [LOWER_LIP_INNER, LOWER_LIP_OUTER]


def base_face(seed=0):
    rng = np.random.default_rng(seed)
    face = rng.normal(scale=30, size=(478, 3))
    face[list(RIGID)] = SCALE * CANONICAL_RIGID
    face[list(LIPS_ALL)] = rng.normal(scale=10, size=(len(LIPS_ALL), 3)) + (0, 45, -50)
    return face


def random_rotation(rng, d=3):
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def random_pose(rng, face):
    s = rng.uniform(0.5, 2)
    return s * face @ random_rotation(rng).T + rng.uniform(-200, 200, size=3)


def make_seq(frames, valid=None):
    t = len(frames)
    valid = np.ones(t, bool) if valid is None else valid
    points = np.where(valid[:, None, None], frames, np.nan)
    return LandmarkSequence(
        points=points,
        fps=25.0,
        timestamps_ms=np.arange(t) * 40,
        valid=valid,
        head_pose=np.tile(np.eye(4), (t, 1, 1)),
    )


def opening_seq(n=20, seed=1):
    """A talking face: lower lip opens by `opening[t]` pixels, head pose random per frame."""
    rng = np.random.default_rng(seed)
    face = base_face()
    opening = 15 * np.abs(np.sin(np.arange(n) / 3))
    frames = []
    for a in opening:
        f = face.copy()
        f[LOWER_LIP, 1] += a
        frames.append(random_pose(rng, f))
    return make_seq(np.array(frames)), face, opening


# similarity_transform


@pytest.mark.parametrize("d", [2, 3])
def test_similarity_recovers_known_transform(d):
    rng = np.random.default_rng(0)
    src = rng.normal(size=(30, d))
    r = random_rotation(rng, d)
    dst = 1.7 * src @ r.T + rng.normal(size=d)
    t = similarity_transform(src, dst)
    assert t.scale == pytest.approx(1.7)
    np.testing.assert_allclose(t.rotation, r, atol=1e-10)
    np.testing.assert_allclose(t.apply(src), dst, atol=1e-10)


def test_similarity_is_batched():
    rng = np.random.default_rng(0)
    dst = rng.normal(size=(10, 3))
    src = np.stack([random_pose(rng, dst) for _ in range(5)])
    t = similarity_transform(src, dst)
    assert t.scale.shape == (5,) and t.rotation.shape == (5, 3, 3)
    np.testing.assert_allclose(t.apply(src), np.broadcast_to(dst, src.shape), atol=1e-10)


def test_similarity_never_reflects():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(20, 3))
    mirrored = src * [-1, 1, 1]
    t = similarity_transform(src, mirrored)
    assert np.linalg.det(t.rotation) == pytest.approx(1)
    assert t.scale > 0


@pytest.mark.parametrize(
    ("src", "dst"),
    [
        (np.zeros((5, 3)), np.ones((5, 3))),  # all points coincide
        (np.ones((2, 3)), np.ones((2, 3))),  # too few points
        (np.ones((5, 3)), np.ones((4, 3))),  # mismatched
        (np.full((5, 3), np.nan), np.ones((5, 3))),
    ],
)
def test_similarity_rejects_bad_input(src, dst):
    with pytest.raises(ValueError):
        similarity_transform(src, dst)


# align


def test_rotate_scale_translate_is_undone_exactly():
    rng = np.random.default_rng(0)
    face = base_face()
    seq = make_seq(np.array([random_pose(rng, face) for _ in range(20)]))
    aligned = align(seq).points.astype(np.float64)
    # Every frame comes out the same, for all 478 points, not only the rigid ones.
    np.testing.assert_allclose(aligned, np.broadcast_to(aligned[0], aligned.shape), atol=1e-3)
    # ...and it is the original frontal face, moved and scaled but not rotated.
    back = similarity_transform(face, aligned[0])
    np.testing.assert_allclose(back.rotation, np.eye(3), atol=1e-6)
    np.testing.assert_allclose(back.apply(face), aligned[0], atol=1e-3)


def test_mouth_opening_survives_alignment_unchanged():
    seq, face, opening = opening_seq()
    aligned = align(seq).points.astype(np.float64)
    # Aligned units are the reference's; recover its scale from a rigid point pair.
    ref_eyes = aligned[0, EYE_OUTER_LEFT] - aligned[0, EYE_OUTER_RIGHT]
    k = np.linalg.norm(ref_eyes) / EYE_DISTANCE
    moved = aligned[:, LOWER_LIP] - aligned[:1, LOWER_LIP]
    expected = k * (opening - opening[0])[:, None]
    np.testing.assert_allclose(
        moved[..., 1], np.broadcast_to(expected, (len(opening), 2)), atol=1e-3
    )
    np.testing.assert_allclose(moved[..., [0, 2]], 0, atol=1e-3)
    # Points that didn't move relative to the head don't move at all.
    still = np.setdiff1d(np.arange(478), LOWER_LIP)
    np.testing.assert_allclose(
        aligned[:, still], np.broadcast_to(aligned[0, still], aligned[:, still].shape), atol=1e-3
    )


def test_reference_is_upright_and_centred():
    rng = np.random.default_rng(0)
    face = base_face()
    seq = make_seq(np.array([random_pose(rng, face) for _ in range(10)]))
    ref = reference_shape(seq)
    assert ref.shape == (len(RIGID), 3)
    np.testing.assert_allclose(ref.mean(axis=0), 0, atol=1e-9)
    rigid = list(RIGID)
    eyes = ref[rigid.index(EYE_OUTER_LEFT)] - ref[rigid.index(EYE_OUTER_RIGHT)]
    assert eyes[0] > 0 and abs(eyes[1]) < 1e-6 and abs(eyes[2]) < 1e-6
    assert ref[rigid.index(10), 1] < ref[rigid.index(197), 1]  # forehead above nose


def test_reference_does_not_depend_on_the_input_pose():
    face = base_face()
    refs = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        refs.append(reference_shape(make_seq(np.array([random_pose(rng, face) for _ in range(8)]))))
    # Same face, different poses and sizes: same shape and orientation, scale aside.
    for ref in refs[1:]:
        t = similarity_transform(ref, refs[0])
        np.testing.assert_allclose(t.rotation, np.eye(3), atol=1e-6)


def test_per_speaker_reference_and_frame_masks():
    seq_a, face, _ = opening_seq(seed=1)
    seq_b, _, _ = opening_seq(seed=2)
    ref = reference_shape([seq_a, seq_b])
    aligned = align(seq_b, ref)
    np.testing.assert_allclose(aligned.meta["alignment"]["reference"], ref, atol=1e-4)
    rigid = aligned.points[:, list(RIGID)].astype(np.float64)
    np.testing.assert_allclose(rigid, np.broadcast_to(ref, rigid.shape), atol=1e-3)

    only_first = np.zeros(len(seq_a), bool)
    only_first[0] = True
    masked = reference_shape([seq_a, seq_b], [only_first, np.zeros(len(seq_b), bool)])
    assert masked.shape == ref.shape
    with pytest.raises(ValueError, match="no usable frames"):
        reference_shape(seq_a, np.zeros(len(seq_a), bool))
    with pytest.raises(ValueError):
        reference_shape(seq_a, np.ones(3, bool))
    with pytest.raises(ValueError):
        reference_shape([seq_a, seq_b], [only_first])


def test_invalid_frames_stay_nan_and_input_is_unchanged():
    seq, _, _ = opening_seq()
    valid = seq.valid.copy()
    valid[[0, 5]] = False
    seq = make_seq(np.nan_to_num(seq.points), valid)
    before = seq.points.copy()
    aligned = align(seq)
    assert np.isnan(aligned.points[~valid]).all()
    assert np.isfinite(aligned.points[valid]).all()
    np.testing.assert_array_equal(aligned.valid, valid)
    np.testing.assert_array_equal(seq.points, before)
    assert "alignment" not in seq.meta
    assert aligned.meta["alignment"]["rigid"] == list(RIGID)
    aligned.head_pose[:] = 0
    assert seq.head_pose[0, 0, 0] == 1  # copied, not shared


def test_aligned_sequence_saves_and_loads(tmp_path):
    seq, _, _ = opening_seq()
    aligned = align(seq)
    loaded = LandmarkSequence.load(aligned.save(tmp_path / "aligned.npz"))
    np.testing.assert_array_equal(loaded.points, aligned.points)
    assert loaded.meta == aligned.meta


def test_bad_reference_shape():
    seq, _, _ = opening_seq()
    with pytest.raises(ValueError, match="reference"):
        align(seq, np.zeros((5, 3)))
