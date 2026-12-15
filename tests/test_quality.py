import json

import numpy as np
import pytest

from lipshape import LandmarkSequence, QualityConfig, quality_flags, quality_report
from lipshape.indices import EYE_OUTER_LEFT, LIPS_ALL
from lipshape.quality import head_angles, spike_scores

IOD = 100.0


def pose_matrix(yaw=0.0, pitch=0.0, roll=0.0):
    y, p, r = np.radians([yaw, pitch, roll])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = ry @ rx @ rz
    m[:3, 3] = [1.0, -2.0, -18.0]  # translation must not affect the angles
    return m


def make_clip(t=50):
    """A good clip: frontal head, lips opening and closing by a few pixels."""
    points = np.zeros((t, 478, 3))
    points[:, EYE_OUTER_LEFT, 0] = IOD
    points[:, list(LIPS_ALL), 1] = 80 + 5 * np.sin(0.3 * np.arange(t))[:, None]
    return LandmarkSequence(
        points=points,
        fps=25.0,
        timestamps_ms=np.arange(t) * 40,
        valid=np.ones(t, dtype=bool),
        head_pose=np.tile(pose_matrix(yaw=5, pitch=-5, roll=3), (t, 1, 1)),
    )


def hide_face(seq, frames):
    seq.valid[frames] = False
    seq.points[frames] = np.nan
    seq.head_pose[frames] = np.nan


@pytest.mark.parametrize(
    "angles", [(0, 0, 0), (30, 0, 0), (0, 30, 0), (0, 0, 30), (-40, 25, -15), (100, -60, 170)]
)
def test_head_angles_recovers_known_rotation(angles):
    m = pose_matrix(*angles)
    np.testing.assert_allclose(head_angles(m[None])[0], angles, atol=1e-9)
    m[:3, :3] *= 2.5  # scale must not matter
    np.testing.assert_allclose(head_angles(m[None])[0], angles, atol=1e-9)


def test_head_angle_signs():
    # MediaPipe pose axes: x right, y up, z out of the face towards the camera.
    forward, up = np.array([0, 0, 1]), np.array([0, 1, 0])
    assert (pose_matrix(yaw=30)[:3, :3] @ forward)[0] > 0  # faces image right
    assert (pose_matrix(pitch=30)[:3, :3] @ forward)[1] < 0  # faces down
    assert (pose_matrix(roll=30)[:3, :3] @ up)[0] < 0  # top of head to image left


def test_head_angles_rejects_bad_shape():
    with pytest.raises(ValueError):
        head_angles(np.eye(4))


def test_good_clip_has_no_flags():
    report = quality_report(make_clip())
    assert report["n_frames"] == 50
    assert [report[k] for k in ("no_face", "pose", "tracking_jump", "any")] == [0, 0, 0, 0]
    assert report["usable"] == 1


@pytest.mark.parametrize(("axis", "limit"), [("yaw", 30), ("pitch", 25), ("roll", 20)])
@pytest.mark.parametrize("sign", [1, -1])
def test_default_pose_limits(axis, limit, sign):
    seq = make_clip()
    seq.head_pose[10:20] = pose_matrix(**{axis: sign * (limit - 1)})  # inside: kept
    seq.head_pose[20:35] = pose_matrix(**{axis: sign * (limit + 1)})  # outside: flagged
    np.testing.assert_array_equal(np.flatnonzero(quality_flags(seq).pose), np.arange(20, 35))
    report = quality_report(seq)
    assert report["pose"] == pytest.approx(0.3)
    assert report["usable"] == pytest.approx(0.7)


def test_occluded_clip_is_flagged():
    seq = make_clip()
    hide_face(seq, slice(10, 30))
    report = quality_report(seq)
    assert report["no_face"] == pytest.approx(0.4)
    # Missing frames are counted once, and the edges of the gap are not spikes.
    assert report["pose"] == report["tracking_jump"] == 0
    assert report["any"] == pytest.approx(0.4)


def test_one_frame_glitch_is_flagged_once():
    seq = make_clip()
    seq.points[20, :, 0] += 0.5 * IOD
    np.testing.assert_array_equal(np.flatnonzero(quality_flags(seq).tracking_jump), [20])


def test_real_movement_is_not_a_spike():
    seq = make_clip()
    # A step (head moves and stays) and a fast steady slide: both big per-frame moves.
    seq.points[20:, :, 0] += 0.5 * IOD
    seq.points[30:40, :, 0] += 0.3 * IOD * np.arange(1, 11)[:, None]
    seq.points[40:, :, 0] += 3 * IOD
    assert not quality_flags(seq).tracking_jump.any()
    assert np.nanmax(spike_scores(seq)) < 0.01


def test_mouth_opening_fast_is_not_a_spike():
    seq = make_clip()
    lips = list(LIPS_ALL)
    # Closed, then a /p/ release that opens by 0.3 IOD in one frame and keeps opening.
    seq.points[20:, lips, 1] += 0.3 * IOD
    seq.points[21:, lips, 1] += 0.1 * IOD
    assert not quality_flags(seq).tracking_jump.any()


def test_spike_score_does_not_depend_on_face_size():
    scores = []
    for size in (0.1, 1, 10):
        seq = make_clip()
        seq.points[20, :, 0] += 0.5 * IOD
        seq.points *= size
        scores.append(spike_scores(seq))
    np.testing.assert_allclose(scores[0], scores[1], atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(scores[2], scores[1], atol=1e-5, equal_nan=True)
    assert scores[1][20] > 0.4


def test_spikes_next_to_gaps_and_ends_are_not_checked():
    seq = make_clip()
    for t in (0, 9, 31, 49):
        seq.points[t, :, 0] += 0.5 * IOD
    hide_face(seq, slice(10, 31))
    score = spike_scores(seq)
    assert np.isnan(score[[0, 9, 31, 49]]).all()
    assert not quality_flags(seq).tracking_jump.any()


def test_overlapping_flags_are_counted_once():
    seq = make_clip()
    seq.points[20, :, 0] += 0.5 * IOD
    seq.head_pose[20] = pose_matrix(yaw=40)
    report = quality_report(seq)
    assert report["pose"] == report["tracking_jump"] == report["any"] == pytest.approx(0.02)


def test_thresholds_come_from_config():
    seq = make_clip()
    seq.head_pose[:] = pose_matrix(yaw=35)
    assert quality_report(seq)["pose"] == 1
    assert quality_report(seq, QualityConfig(max_yaw=40))["pose"] == 0
    seq = make_clip()
    seq.points[20, :, 0] += 0.04 * IOD
    score = spike_scores(seq)[20]
    assert not quality_flags(seq).tracking_jump.any()
    assert quality_flags(seq, QualityConfig(max_spike=score / 2)).tracking_jump[20]


def test_face_without_pose_is_flagged():
    seq = make_clip()
    seq.head_pose[7] = np.nan
    np.testing.assert_array_equal(np.flatnonzero(quality_flags(seq).pose), [7])


def test_sequence_without_head_pose_raises():
    seq = make_clip()
    seq.head_pose = None
    with pytest.raises(ValueError, match="head_pose"):
        quality_report(seq)


@pytest.mark.parametrize("t", [0, 1, 2, 5])
def test_clip_with_no_faces(t):
    seq = make_clip(t)
    hide_face(seq, slice(None))
    report = quality_report(seq)
    assert report["no_face"] == (1.0 if t else 0.0)
    assert report["usable"] == 0


def test_report_is_json_serialisable_and_records_thresholds():
    report = quality_report(make_clip(), QualityConfig(max_yaw=15))
    assert json.loads(json.dumps(report)) == report
    assert report["config"] == {"max_yaw": 15, "max_pitch": 25, "max_roll": 20, "max_spike": 0.05}


@pytest.mark.parametrize("bad", [{"max_yaw": 0}, {"max_pitch": -5}, {"max_spike": 0}])
def test_config_rejects_bad_thresholds(bad):
    with pytest.raises(ValueError):
        QualityConfig(**bad)


def test_flags_do_not_change_the_sequence():
    seq = make_clip()
    seq.head_pose[:] = pose_matrix(yaw=40)
    quality_report(seq)
    assert seq.valid.all()
