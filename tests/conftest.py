import cv2
import numpy as np
import pytest


def write_video(path, n_frames=10, fps=25.0, size=(64, 48)):
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((h, w, 3), (i * 20) % 256, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def blank_video(tmp_path):
    return write_video(tmp_path / "blank.mp4")
