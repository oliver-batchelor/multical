from os import path

import cv2
import numpy as np
import pytest

from multical import board
from multical.board import CheckerboardBoard
from multical.camera import Camera
from multical.transform import rtvec

example_boards = path.join(path.dirname(__file__), "..", "example_boards")

image_size = (1280, 960)
intrinsic = np.array([[1000.0, 0, 640.0], [0, 1000.0, 480.0], [0, 0, 1]])

pixels_mm = 2
margin_mm = 20


def make_board():
  return CheckerboardBoard(size=(8, 5), square_length=0.03)


def board_to_image(b, rvec, tvec):
  """ Homography from pixels of b.draw(pixels_mm, margin_mm) to the camera image """
  pixels_m = pixels_mm * 1000
  # board point (x, y) in metres is at pixel x * pixels_m + margin - 0.5
  offset = 0.5 / pixels_m - margin_mm / 1000
  drawing_to_board = np.array([
    [1 / pixels_m, 0, offset],
    [0, 1 / pixels_m, offset],
    [0, 0, 1]])

  r, _ = cv2.Rodrigues(np.array(rvec, dtype=np.float64))
  board_to_camera = np.stack([r[:, 0], r[:, 1], np.array(tvec, dtype=np.float64)], axis=1)
  return intrinsic @ board_to_camera @ drawing_to_board


def render(b, rvec, tvec):
  homography = board_to_image(b, rvec, tvec)
  return cv2.warpPerspective(b.draw(pixels_mm, margin_mm), homography, image_size,
    flags=cv2.INTER_AREA, borderValue=255)


def project(b, rvec, tvec):
  points, _ = cv2.projectPoints(b.points, np.array(rvec, dtype=np.float64),
    np.array(tvec, dtype=np.float64), intrinsic, np.zeros(5))
  return points.reshape(-1, 2)


# (rvec, tvec) of board views, including views rotated by about 90 and 180 degrees
views = [
  ([0.1, -0.2, 0.0], [-0.1, -0.05, 0.6]),
  ([-0.3, 0.1, 0.5], [-0.08, -0.08, 0.5]),
  ([0.2, 0.3, 1.6], [0.05, -0.1, 0.55]),
  ([0.1, -0.1, 3.1], [0.1, 0.05, 0.6]),
  ([-0.2, -0.3, -1.4], [-0.05, 0.1, 0.5]),
  ([0.4, 0.0, -2.5], [0.08, 0.07, 0.7]),
]


def test_load_config():
  boards = board.load_config(path.join(example_boards, "checkerboard_8x5.yaml"))
  b = boards["checkerboard_8x5"]

  assert isinstance(b, CheckerboardBoard)
  assert b == make_board()
  assert b.num_points == 7 * 4
  assert b.points.shape == (28, 3)
  assert np.allclose(b.points[[0, 1, 7]], [[0.03, 0.03, 0], [0.06, 0.03, 0], [0.03, 0.06, 0]])
  assert b.mesh.polygons.shape == (6 * 3, 5)


def test_symmetric_size_rejected():
  with pytest.raises(AssertionError, match="180 degree"):
    CheckerboardBoard(size=(8, 6), square_length=0.03)
  with pytest.raises(AssertionError, match="180 degree"):
    CheckerboardBoard(size=(7, 5), square_length=0.03)


def test_draw():
  b = make_board()
  image = b.draw(pixels_mm, margin_mm)
  margin = margin_mm * pixels_mm
  square = 30 * pixels_mm

  assert image.shape == (5 * square + 2 * margin, 8 * square + 2 * margin)
  assert image[margin + square // 2, margin + square // 2] == 0
  assert image[margin + square // 2, margin + square + square // 2] == 255
  assert image[margin // 2, margin // 2] == 255


@pytest.mark.parametrize("rvec, tvec", views)
def test_detect(rvec, tvec):
  b = make_board()
  detections = b.detect(render(b, rvec, tvec))

  assert np.array_equal(detections.ids, np.arange(28))
  assert b.has_min_detections(detections)

  errors = np.linalg.norm(detections.corners - project(b, rvec, tvec), axis=1)
  assert errors.max() < 0.3


def test_partial_board_not_detected():
  b = make_board()
  rvec, tvec = views[0]
  image = render(b, rvec, tvec)
  corners = project(b, rvec, tvec)

  # cover the right hand part of the board
  x = int(corners[:, 0].max() - 20)
  image[:, x:] = 255

  detections = b.detect(image)
  assert detections.ids.size == 0
  assert not b.has_min_detections(detections)


def test_estimate_pose():
  b = make_board()
  rvec, tvec = views[2]
  camera = Camera(image_size=image_size, intrinsic=intrinsic, dist=np.zeros(5))

  detections = b.detect(render(b, rvec, tvec))
  pose, error = b.estimate_pose_points(camera, detections)

  estimated_rvec, estimated_tvec = rtvec.split(pose)
  assert error < 0.5
  assert np.allclose(estimated_rvec, rvec, atol=1e-2)
  assert np.allclose(estimated_tvec, tvec, atol=1e-3)


def test_calibrate_intrinsics():
  b = make_board()
  # enough views for outlier rejection, all of them with the same number of points
  calibration_views = [
    ([0.4 * np.sin(k), 0.4 * np.cos(k), 0.4 * k], [0.06 * np.cos(k), 0.05 * np.sin(k), 0.55 + 0.01 * k])
    for k in range(16)]
  detections = [[b.detect(render(b, rvec, tvec))] for rvec, tvec in calibration_views]

  camera, error = Camera.calibrate([b], 1.0, detections, image_size, max_images=12)

  assert error < 0.5
  assert np.allclose(camera.intrinsic, intrinsic, rtol=0.01)


def test_copy():
  b = make_board()
  adjusted = b.points + 0.001

  adjusted_board = b.with_params(adjusted)
  assert isinstance(adjusted_board, CheckerboardBoard)
  assert adjusted_board == b
  assert np.allclose(adjusted_board.adjusted_points, adjusted)
