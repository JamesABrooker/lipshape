from types import SimpleNamespace

import numpy as np
import pytest

from lipshape import LandmarkSequence
from lipshape.cli import main
from lipshape.extract import extract


class FakeLandmarker:
    """Stands in for MediaPipe: a face on even frames, none on odd frames."""

    def __init__(self, model):
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def detect_for_video(self, image, ts):
        self.calls.append(ts)
        if len(self.calls) % 2 == 0:
            return SimpleNamespace(
                face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[]
            )
        lm = [SimpleNamespace(x=0.5, y=0.25, z=-0.1) for _ in range(478)]
        bs = [SimpleNamespace(score=0.3) for _ in range(52)]
        return SimpleNamespace(
            face_landmarks=[lm], face_blendshapes=[bs], facial_transformation_matrixes=[np.eye(4)]
        )


def fake_extract(video, **kw):
    return extract(
        video, model="fake.task", _landmarker_factory=FakeLandmarker,
        _image_factory=lambda rgb: rgb, **kw,
    )  # fmt: skip


def test_missing_faces_are_invalid_not_dropped(blank_video):
    seq = fake_extract(blank_video, speaker="spk01")
    assert len(seq) == 10  # every frame kept
    np.testing.assert_array_equal(seq.valid, [True, False] * 5)
    assert np.isnan(seq.points[~seq.valid]).all()
    assert np.isnan(seq.blendshapes[~seq.valid]).all()
    np.testing.assert_array_equal(seq.timestamps_ms, np.arange(10) * 40)


def test_points_are_in_pixels(blank_video):
    seq = fake_extract(blank_video)
    # 64x48 frame: x = 0.5 * 64, y = 0.25 * 48, z = -0.1 * 64
    np.testing.assert_allclose(seq.points[0, 0], [32.0, 12.0, -6.4], rtol=1e-6)
    np.testing.assert_allclose(seq.head_pose[0], np.eye(4))
    np.testing.assert_allclose(seq.blendshapes[0], 0.3)


def test_meta(blank_video):
    seq = fake_extract(blank_video, speaker="spk01")
    assert seq.meta["speaker"] == "spk01"
    assert seq.meta["width"] == 64 and seq.meta["height"] == 48
    assert seq.meta["source"] == str(blank_video)


def test_overlay_cli(blank_video, tmp_path):
    npz = fake_extract(blank_video).save(tmp_path / "lm.npz")
    out = tmp_path / "overlay.mp4"
    assert main(["overlay", str(blank_video), str(npz), "-o", str(out), "--zoom"]) == 0
    assert out.stat().st_size > 0


def test_real_model_on_blank_video(blank_video, tmp_path):
    """End-to-end with MediaPipe. A blank video has no face, so all frames are invalid."""
    from lipshape.model import model_path

    try:
        path = model_path()
    except OSError as e:  # offline (URLError is an OSError)
        pytest.skip(f"model unavailable: {e}")
    out = tmp_path / "lm.npz"
    assert main(["extract", str(blank_video), "-o", str(out), "--model", str(path)]) == 0
    seq = LandmarkSequence.load(out)
    assert len(seq) == 10
    assert seq.n_valid == 0
