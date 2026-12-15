import pytest

from lipshape import indices as ix


def all_index_sets():
    return {
        "LIPS_ALL": ix.LIPS_ALL,
        "LIPS_INNER": ix.LIPS_INNER,
        "LIPS_OUTER": ix.LIPS_OUTER,
        "RIGID": ix.RIGID,
        "NAMED_POINTS": tuple(ix.NAMED_POINTS.values()),
    }


@pytest.mark.parametrize("name", list(all_index_sets()))
def test_indices_in_range_and_unique(name):
    idx = all_index_sets()[name]
    assert all(0 <= i < ix.N_LANDMARKS for i in idx)
    assert len(set(idx)) == len(idx)


def test_lip_sets():
    assert len(ix.LIPS_INNER) == len(ix.LIPS_OUTER) == 20
    assert set(ix.LIPS_INNER).isdisjoint(ix.LIPS_OUTER)
    assert set(ix.LIPS_ALL) == set(ix.LIPS_INNER) | set(ix.LIPS_OUTER)


def test_rigid_does_not_overlap_lips():
    assert set(ix.RIGID).isdisjoint(ix.LIPS_ALL)


def test_rigid_excludes_jaw_nose_tip_and_temples():
    assert ix.CHIN not in ix.RIGID
    assert ix.NOSE_TIP not in ix.RIGID
    assert set(ix.RIGID).isdisjoint(ix.RIGID_TEMPLES)


def test_named_lip_points_are_in_lip_sets():
    assert {ix.UPPER_LIP_INNER, ix.LOWER_LIP_INNER} <= set(ix.LIPS_INNER)
    assert {ix.UPPER_LIP_OUTER, ix.LOWER_LIP_OUTER} <= set(ix.LIPS_OUTER)
    assert {ix.MOUTH_CORNER_RIGHT, ix.MOUTH_CORNER_LEFT} <= set(ix.LIPS_OUTER)


def test_lips_match_mediapipe():
    vision = pytest.importorskip("mediapipe.tasks.python.vision")
    conns = vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS
    mp_lips = {i for c in conns for i in (c.start, c.end)}
    assert set(ix.LIPS_ALL) == mp_lips
