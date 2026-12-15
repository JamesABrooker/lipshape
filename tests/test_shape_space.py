import json

import numpy as np
import pytest

from lipshape import ShapeSpace
from lipshape.normalise import NotFittedError

SPEAKERS = ["spk1", "spk0"]


def lip_data(n=500, seed=0):
    """(n, 40, 3) shapes with a known, steeply falling variance spectrum, plus NaN rows."""
    rng = np.random.default_rng(seed)
    scales = 0.5 ** np.arange(120)  # each direction has a quarter of the previous variance
    basis, _ = np.linalg.qr(rng.normal(size=(120, 120)))
    mean = rng.normal(size=120)
    x = (rng.normal(size=(n, 120)) * scales) @ basis.T + mean
    x[[3, 7]] = np.nan  # frames without a face
    return x.reshape(n, 40, 3)


def finite_rows(shapes):
    x = shapes.reshape(len(shapes), -1)
    return x[np.isfinite(x).all(axis=1)]


# Done when: reconstruction error matches the discarded variance


@pytest.mark.parametrize("k", [1, 3, 8, 20])
def test_reconstruction_error_matches_discarded_variance(k):
    shapes = lip_data()
    space = ShapeSpace(n_components=k).fit(shapes, SPEAKERS)
    x = finite_rows(shapes)
    error = ((x - finite_rows(space.reconstruct(shapes))) ** 2).sum(axis=1).mean()

    total = x.var(axis=0, ddof=1).sum()
    discarded = total * (1 - space.explained_variance_ratio_.sum())
    n = len(x)
    assert error == pytest.approx(discarded * (n - 1) / n, rel=1e-9)


def test_reconstruction_error_matches_on_new_data_in_expectation():
    # lip_data draws the same basis for the same seed, so this is new data from the
    # same distribution (its first 500 rows repeat the training data; the rest are new).
    space = ShapeSpace(n_components=5).fit(lip_data(seed=0), SPEAKERS)
    new = finite_rows(lip_data(n=20000, seed=0))[500:]
    error = ((new - space.reconstruct(new)) ** 2).sum(axis=1).mean()
    discarded = (space.full_explained_variance_ratio_[5:]).sum()
    total = new.var(axis=0, ddof=1).sum()
    assert error / total == pytest.approx(discarded, rel=0.1)


def test_keep_all_reconstructs_exactly():
    shapes = lip_data()
    space = ShapeSpace(keep_all=True).fit(shapes, SPEAKERS)
    assert space.n_components_ == 120
    np.testing.assert_allclose(space.reconstruct(shapes), shapes, atol=1e-10)
    assert space.explained_variance_ratio_.sum() == pytest.approx(1)


# Choosing the number of components


@pytest.mark.parametrize("variance", [0.5, 0.9, 0.95, 0.99, 1.0])
def test_variance_picks_the_fewest_components(variance):
    space = ShapeSpace(variance=variance).fit(lip_data(), SPEAKERS)
    cumulative = np.cumsum(space.full_explained_variance_ratio_)
    k = space.n_components_
    assert cumulative[k - 1] >= variance - 1e-9
    if k > 1:
        assert cumulative[k - 2] < variance


def test_default_is_95_percent():
    space = ShapeSpace().fit(lip_data(), SPEAKERS)
    assert space.variance == 0.95
    assert space.explained_variance_ratio_.sum() >= 0.95


@pytest.mark.parametrize(
    "kwargs",
    [
        {"variance": 0.9, "n_components": 3},
        {"variance": 0.9, "keep_all": True},
        {"n_components": 3, "keep_all": True},
        {"variance": 0},
        {"variance": 1.5},
        {"n_components": 0},
        {"n_components": 2.5},
    ],
)
def test_bad_settings(kwargs):
    with pytest.raises(ValueError):
        ShapeSpace(**kwargs)


def test_too_many_components():
    with pytest.raises(ValueError, match="at most"):
        ShapeSpace(n_components=121).fit(lip_data(), SPEAKERS)
    # 10 frames, 2 without a face: 8 frames have at most 7 non-trivial axes.
    with pytest.raises(ValueError, match="at most 7"):
        ShapeSpace(n_components=8).fit(lip_data(n=10), SPEAKERS)
    assert ShapeSpace(keep_all=True).fit(lip_data(n=10), SPEAKERS).n_components_ == 7


# Correctness


def test_matches_scikit_learn():
    from sklearn.decomposition import PCA

    shapes = lip_data()
    x = finite_rows(shapes)
    ours = ShapeSpace(n_components=10).fit(shapes, SPEAKERS)
    ref = PCA(n_components=10).fit(x)
    np.testing.assert_allclose(ours.explained_variance_, ref.explained_variance_, rtol=1e-9)
    np.testing.assert_allclose(
        ours.explained_variance_ratio_, ref.explained_variance_ratio_, rtol=1e-9
    )
    # Same axes up to sign.
    dots = np.abs((ours.components_ * ref.components_).sum(axis=1))
    np.testing.assert_allclose(dots, 1, atol=1e-9)


def test_components_are_orthonormal_with_fixed_signs():
    space = ShapeSpace(n_components=10).fit(lip_data(), SPEAKERS)
    c = space.components_
    np.testing.assert_allclose(c @ c.T, np.eye(10), atol=1e-10)
    biggest = c[np.arange(10), np.abs(c).argmax(axis=1)]
    assert (biggest > 0).all()
    again = ShapeSpace(n_components=10).fit(lip_data()[::-1], SPEAKERS)  # same data, reordered
    np.testing.assert_allclose(again.components_, c, atol=1e-8)


@pytest.mark.parametrize("whiten", [False, True])
def test_training_coordinates(whiten):
    shapes = lip_data()
    space = ShapeSpace(n_components=6, whiten=whiten).fit(shapes, SPEAKERS)
    z = finite_rows(space.transform(shapes))
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-10)
    expected = np.ones(6) if whiten else space.explained_variance_
    np.testing.assert_allclose(z.var(axis=0, ddof=1), expected, rtol=1e-9)
    np.testing.assert_allclose(np.corrcoef(z.T), np.eye(6), atol=1e-9)
    np.testing.assert_allclose(
        space.inverse_transform(space.transform(shapes)), space.reconstruct(shapes)
    )


# Shapes and layouts


def test_layouts():
    shapes = lip_data()
    space = ShapeSpace(n_components=4).fit(shapes, SPEAKERS)
    flat = shapes.reshape(len(shapes), 120)
    np.testing.assert_array_equal(space.transform(shapes), space.transform(flat))
    assert space.transform(shapes[0]).shape == (4,)  # one frame
    assert space.transform(shapes.reshape(10, 50, 40, 3)).shape == (10, 50, 4)  # clips x frames
    assert space.inverse_transform(np.zeros(4)).shape == (40, 3)
    assert space.inverse_transform(np.zeros((2, 7, 4))).shape == (2, 7, 40, 3)
    flat_space = ShapeSpace(n_components=4).fit(flat, SPEAKERS)
    assert flat_space.inverse_transform(np.zeros((3, 4))).shape == (3, 120)
    assert space.reconstruct(flat).shape == flat.shape  # same layout back
    with pytest.raises(ValueError):  # fitted on flat rows, so (40, 3) is unknown to it
        flat_space.transform(shapes)


def test_nan_frames_give_nan_coordinates():
    shapes = lip_data()
    z = ShapeSpace(n_components=4).fit(shapes, SPEAKERS).transform(shapes)
    assert np.isnan(z[[3, 7]]).all()
    assert np.isfinite(np.delete(z, [3, 7], axis=0)).all()


def test_wrong_input_shapes():
    space = ShapeSpace(n_components=4).fit(lip_data(), SPEAKERS)
    with pytest.raises(ValueError):
        space.transform(np.zeros((5, 20, 3)))
    with pytest.raises(ValueError):
        space.inverse_transform(np.zeros((5, 3)))
    with pytest.raises(ValueError):
        ShapeSpace().fit(np.zeros(10), SPEAKERS)


def test_degenerate_data():
    with pytest.raises(ValueError, match="at least 2"):
        ShapeSpace().fit(np.full((5, 40, 3), np.nan), SPEAKERS)
    with pytest.raises(ValueError, match="identical"):
        ShapeSpace().fit(np.ones((5, 40, 3)), SPEAKERS)


def test_unfitted():
    space = ShapeSpace()
    for call in (lambda: space.transform(np.zeros((40, 3))), lambda: space.save("x")):
        with pytest.raises(NotFittedError):
            call()


# Saving


@pytest.mark.parametrize("kwargs", [{}, {"n_components": 7, "whiten": True}, {"keep_all": True}])
def test_save_load_round_trip(tmp_path, kwargs):
    import lipshape

    shapes = lip_data()
    space = ShapeSpace(**kwargs).fit(shapes, SPEAKERS, meta={"divide_std": False})
    path = space.save(tmp_path / "space")
    assert path.suffix == ".npz"
    loaded = ShapeSpace.load(path)
    np.testing.assert_array_equal(loaded.transform(shapes), space.transform(shapes))
    ones = np.ones(space.n_components_)
    np.testing.assert_array_equal(loaded.inverse_transform(ones), space.inverse_transform(ones))
    np.testing.assert_array_equal(loaded.explained_variance_ratio_, space.explained_variance_ratio_)
    np.testing.assert_array_equal(
        loaded.full_explained_variance_ratio_, space.full_explained_variance_ratio_
    )
    assert loaded.n_components_ == space.n_components_
    assert loaded.speakers_ == ["spk0", "spk1"]  # sorted, deduplicated
    assert loaded.meta_ == {"divide_std": False}
    assert loaded.n_samples_ == 498
    assert loaded.lipshape_version_ == space.lipshape_version_ == lipshape.__version__
    assert (loaded.variance, loaded.n_components, loaded.keep_all, loaded.whiten) == (
        space.variance, space.n_components, space.keep_all, space.whiten,
    )  # fmt: skip


def test_saved_file_needs_no_pickle(tmp_path):
    path = ShapeSpace().fit(lip_data(), SPEAKERS).save(tmp_path / "s.npz")
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(str(data["info_json"]))
    assert info["speakers"] == ["spk0", "spk1"]


def test_load_rejects_other_format_versions(tmp_path):
    path = ShapeSpace().fit(lip_data(), SPEAKERS).save(tmp_path / "s.npz")
    with np.load(path) as d:
        arrays = dict(d)
    arrays["format_version"] = np.array(2)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="format version 2"):
        ShapeSpace.load(path)


def test_meta_must_be_json():
    with pytest.raises(TypeError):
        ShapeSpace().fit(lip_data(), SPEAKERS, meta={"bad": object()})
