import numpy as np
import pytest

from lipshape import LandmarkSequence, align, compute_measures
from lipshape.align import CANONICAL_RIGID
from lipshape.indices import (
    CHIN,
    LIPS_ALL,
    LOWER_LIP_INNER,
    LOWER_LIP_OUTER,
    MOUTH_CORNER_LEFT,
    MOUTH_CORNER_RIGHT,
    NOSE_TIP,
    RIGID,
    UPPER_LIP_INNER,
    UPPER_LIP_OUTER,
)
from lipshape.measures import MEASURES, interpolate_gaps, raw_measures, smooth

SIZE = 10.0  # px per canonical unit
IOD = SIZE * np.linalg.norm(CANONICAL_RIGID[-1] - CANONICAL_RIGID[6])


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def face(aperture=0.0, width=0.5, jaw=1.0, protrusion=0.2):
    """A frontal face (pixel axes) whose measures, in IOD units, are exactly as given."""
    f = np.random.default_rng(0).normal(scale=30, size=(478, 3))
    f[list(RIGID)] = SIZE * CANONICAL_RIGID
    lips = list(LIPS_ALL)
    f[lips] = (0, 50, -50)
    f[UPPER_LIP_INNER] = (0, 50, -50)
    f[LOWER_LIP_INNER] = (0, 50 + aperture * IOD, -50)
    f[MOUTH_CORNER_RIGHT] = (-width * IOD / 2, 50, -50)
    f[MOUTH_CORNER_LEFT] = (width * IOD / 2, 50, -50)
    f[UPPER_LIP_OUTER] = (0, 45, -50 - protrusion * IOD)
    f[LOWER_LIP_OUTER] = (0, 55, -50 - protrusion * IOD)
    f[NOSE_TIP] = (0, 0, -60)
    f[CHIN] = (0, jaw * IOD, -60)
    return f


def make_seq(faces, valid=None, seed=0, fps=25.0):
    """Faces given a random head pose per frame, as pixel landmarks."""
    rng = np.random.default_rng(seed)
    frames = [
        rng.uniform(0.5, 2) * f @ random_rotation(rng).T + rng.uniform(-100, 100, 3) for f in faces
    ]
    t = len(frames)
    valid = np.ones(t, bool) if valid is None else np.asarray(valid)
    points = np.where(valid[:, None, None], np.array(frames), np.nan)
    return LandmarkSequence(points, fps, np.round(np.arange(t) * 1000 / fps), valid)


# Raw measures


def test_measures_are_exact_in_iod_units_whatever_the_pose():
    apertures = np.linspace(0, 0.15, 12)
    seq = align(
        make_seq([face(aperture=a, width=0.55, jaw=0.95, protrusion=0.18) for a in apertures])
    )
    raw = raw_measures(seq)
    np.testing.assert_allclose(raw[:, 0], apertures, atol=1e-5)
    np.testing.assert_allclose(raw[:, 1], 0.55, atol=1e-5)
    np.testing.assert_allclose(raw[:, 2], 0.95, atol=1e-5)
    np.testing.assert_allclose(raw[:, 3], 0.18, atol=1e-5)


def test_protrusion_sign():
    out = raw_measures(align(make_seq([face(protrusion=0.3), face(protrusion=-0.1)])))[:, 3]
    np.testing.assert_allclose(out, [0.3, -0.1], atol=1e-5)  # positive = centre nearer camera


def test_measures_need_an_aligned_sequence():
    with pytest.raises(ValueError, match="not aligned"):
        raw_measures(make_seq([face()] * 3))


def test_invalid_frames_are_nan():
    valid = np.array([True, False, True, True])
    raw = raw_measures(align(make_seq([face()] * 4, valid)))
    assert np.isnan(raw[1]).all() and np.isfinite(raw[[0, 2, 3]]).all()


# Gap interpolation


def gappy(n=20, gaps=((5, 6), (10, 13), (15, 19))):
    values = np.arange(n, dtype=float)[:, None] * [1.0, -2.0]
    valid = np.ones(n, bool)
    for a, b in gaps:
        valid[a:b] = False
    values[~valid] = np.nan
    return values, valid, np.arange(n) * 40


def test_short_gaps_are_filled_linearly_and_long_ones_kept():
    values, valid, t = gappy(gaps=((5, 6), (8, 11), (12, 16)))  # 1, 3 and 4 frames
    out, new_valid, filled = interpolate_gaps(values, valid, t, max_gap=3)
    np.testing.assert_array_equal(np.flatnonzero(filled), [5, 8, 9, 10])
    np.testing.assert_allclose(out[filled], np.array([5, 8, 9, 10])[:, None] * [1.0, -2.0])
    assert np.isnan(out[12:16]).all() and not new_valid[12:16].any()
    np.testing.assert_array_equal(new_valid, valid | filled)


def test_gaps_at_the_ends_are_not_filled():
    values, valid, t = gappy(gaps=((0, 2), (18, 20)))
    out, new_valid, filled = interpolate_gaps(values, valid, t)
    assert not filled.any()
    assert np.isnan(out[[0, 1, 18, 19]]).all()


def test_interpolation_uses_timestamps():
    values = np.array([0.0, np.nan, 10.0])
    out, _, _ = interpolate_gaps(values, np.array([True, False, True]), np.array([0, 10, 40]))
    assert out[1] == pytest.approx(2.5)


def test_max_gap_zero_fills_nothing():
    values, valid, t = gappy()
    _, new_valid, filled = interpolate_gaps(values, valid, t, max_gap=0)
    assert not filled.any()
    np.testing.assert_array_equal(new_valid, valid)


def test_interpolation_rejects_bad_input():
    with pytest.raises(ValueError):
        interpolate_gaps(np.zeros(3), np.ones(4, bool), np.arange(3))
    with pytest.raises(ValueError):
        interpolate_gaps(np.zeros(3), np.ones(3, bool), np.arange(3), max_gap=-1)


# Smoothing


def test_quadratics_pass_through_and_velocity_is_exact():
    fps = 25.0
    t = np.arange(40) / fps
    y = 0.1 + 0.3 * t - 0.2 * t**2  # a window-5, order-2 filter keeps quadratics exactly
    valid = np.ones(40, bool)
    np.testing.assert_allclose(smooth(y, valid, fps), y, atol=1e-12)
    np.testing.assert_allclose(smooth(y, valid, fps, deriv=1), 0.3 - 0.4 * t, atol=1e-10)


def test_smoothing_reduces_noise():
    rng = np.random.default_rng(0)
    y = np.sin(np.arange(200) / 8) + rng.normal(scale=0.1, size=200)
    clean = np.sin(np.arange(200) / 8)
    out = smooth(y, np.ones(200, bool), 25.0)
    assert np.abs(out - clean).std() < 0.75 * np.abs(y - clean).std()


def test_smoothing_never_crosses_a_gap():
    y = np.r_[np.zeros(10), np.nan, 100 * np.ones(10)]
    valid = np.isfinite(y)
    out = smooth(y, valid, 25.0)
    np.testing.assert_allclose(out[:10], 0, atol=1e-12)
    np.testing.assert_allclose(out[11:], 100, atol=1e-10)
    assert np.isnan(out[10])


def test_short_runs():
    y = np.array([1.0, 2.0, 4.0, np.nan, 5.0, 6.0, np.nan, 7.0])
    valid = np.isfinite(y)
    out = smooth(y, valid, 25.0)  # runs of 3, 2 and 1 frames
    np.testing.assert_allclose(out[:3], y[:3])  # 3 points fit a quadratic exactly
    np.testing.assert_allclose(out[[4, 5, 7]], y[[4, 5, 7]])  # too short: left as is
    vel = smooth(y, valid, 25.0, deriv=1)
    assert np.isfinite(vel[:3]).all()
    assert np.isnan(vel[[4, 5, 7]]).all()


@pytest.mark.parametrize("kwargs", [{"window": 4}, {"window": 0}, {"polyorder": 5}, {"deriv": -1}])
def test_smooth_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        smooth(np.zeros(10), np.ones(10, bool), 25.0, **kwargs)


# compute_measures


def test_compute_measures_end_to_end():
    fps = 25.0
    t = np.arange(50) / fps
    apertures = 0.06 + 0.05 * np.sin(2 * np.pi * 2 * t)  # opening and closing at 2 Hz
    valid = np.ones(50, bool)
    valid[[10, 30, 31, 32, 40, 41, 42, 43]] = False  # gaps of 1, 3 and 4 frames
    m = compute_measures(align(make_seq([face(aperture=a) for a in apertures], valid)))
    assert len(m) == 50 and m.smoothed and m.names == MEASURES
    np.testing.assert_array_equal(np.flatnonzero(m.interpolated), [10, 30, 31, 32])
    assert not m.valid[40:44].any() and np.isnan(m.values[40:44]).all()
    ok = m.valid & ~m.interpolated
    # Smoothing a 2 Hz sine at 25 fps barely changes it.
    np.testing.assert_allclose(m["aperture"][ok], apertures[ok], atol=0.006)
    expected_velocity = 0.05 * 2 * np.pi * 2 * np.cos(2 * np.pi * 2 * t)
    # Away from run edges and from filled gaps (filled with straight lines, not the sine).
    near_fill = np.convolve(m.interpolated, np.ones(5), "same") > 0
    inner = ok & (np.convolve(m.valid, np.ones(5), "same") == 5) & ~near_fill
    # A window-5, order-2 derivative keeps 86% of a 2 Hz movement at 25 fps.
    np.testing.assert_allclose(
        m["aperture_velocity"][inner], 0.86 * expected_velocity[inner], atol=0.01
    )
    np.testing.assert_allclose(m["width"][ok], 0.5, atol=1e-5)
    np.testing.assert_allclose(m["width_velocity"][ok], 0, atol=1e-3)


@pytest.mark.parametrize(
    ("hz", "order2", "order3"), [(2, 0.86, 1.00), (4, 0.53, 0.97), (5, 0.34, 0.93)]
)
def test_velocity_gain_by_polyorder(hz, order2, order3):
    fps = 25.0
    t = np.arange(400) / fps
    y = np.sin(2 * np.pi * hz * t)
    valid = np.ones(400, bool)
    true_amp = 2 * np.pi * hz
    for po, gain in ((2, order2), (3, order3)):
        vel = smooth(y, valid, fps, window=5, polyorder=po, deriv=1)[10:-10]
        assert np.abs(vel).max() / true_amp == pytest.approx(gain, abs=0.01)
    # With window 5, order 3 smooths values exactly as order 2 does, except in the 2 frames
    # at each end of a run, where the edge fit uses the polynomial order.
    o3, o2 = smooth(y, valid, fps, 5, 3), smooth(y, valid, fps, 5, 2)
    np.testing.assert_allclose(o3[2:-2], o2[2:-2], atol=1e-12)


def test_velocity_polyorder_option():
    apertures = 0.06 + 0.05 * np.sin(2 * np.pi * 4 * np.arange(30) / 25)
    seq = align(make_seq([face(aperture=a) for a in apertures]))
    default = compute_measures(seq)
    better = compute_measures(seq, velocity_polyorder=3)
    np.testing.assert_array_equal(default.values, better.values)
    amp = 0.05 * 2 * np.pi * 4
    inner = slice(5, -5)
    assert np.abs(default["aperture_velocity"][inner]).max() < 0.6 * amp
    assert np.abs(better["aperture_velocity"][inner]).max() > 0.9 * amp


def test_smoothed_distances_never_go_negative():
    apertures = np.r_[np.full(5, 0.1), 0.0, np.full(5, 0.1)]  # a one-frame closure
    m = compute_measures(align(make_seq([face(aperture=a) for a in apertures])))
    assert (m["aperture"][m.valid] >= 0).all()


def test_without_smoothing():
    apertures = np.linspace(0, 0.1, 10)
    m = compute_measures(align(make_seq([face(aperture=a) for a in apertures])), smoothing=False)
    assert not m.smoothed
    np.testing.assert_allclose(m["aperture"], apertures, atol=1e-5)
    np.testing.assert_allclose(m["aperture_velocity"], 0.1 / 9 * 25, rtol=1e-3)


def test_unknown_measure():
    m = compute_measures(align(make_seq([face()] * 5)))
    for bad in ("teeth", "teeth_velocity", "velocity"):
        with pytest.raises(KeyError):
            m[bad]


def test_no_frames_gives_no_measures():
    seq = LandmarkSequence(np.zeros((0, 478, 3)), 25.0, np.zeros(0), np.zeros(0, bool))
    values, valid, filled = interpolate_gaps(np.zeros((0, 4)), seq.valid, seq.timestamps_ms)
    assert values.shape == (0, 4) and len(valid) == len(filled) == 0
