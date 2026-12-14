import itertools
import shutil
import subprocess
import warnings

import numpy as np
import pytest

from lipshape.video import VariableFrameRateWarning, read_video


def test_reads_rgb_frames_and_timestamps(blank_video):
    with read_video(blank_video) as reader:
        assert reader.fps == pytest.approx(25.0)
        assert (reader.width, reader.height) == (64, 48)
        with warnings.catch_warnings():
            warnings.simplefilter("error", VariableFrameRateWarning)
            frames = list(reader)
    assert len(frames) == 10
    rgb, _ = frames[0]
    assert rgb.shape == (48, 64, 3) and rgb.dtype == np.uint8
    ts = [t for _, t in frames]
    assert ts[0] == 0
    assert all(b > a for a, b in itertools.pairwise(ts))
    assert ts[1] == 40
    assert reader.is_variable_frame_rate is False


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_video(tmp_path / "nope.mp4")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_warns_on_variable_frame_rate(tmp_path):
    path = tmp_path / "vfr.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi",
         "-i", "testsrc=size=64x48:rate=30:duration=1",
         "-vf", "setpts='(if(lt(N,15),N,15+(N-15)*2))/30/TB'",
         "-fps_mode", "vfr", str(path)],
        check=True,
    )  # fmt: skip
    with read_video(path) as reader, pytest.warns(VariableFrameRateWarning):
        list(reader)
    assert reader.is_variable_frame_rate is True
