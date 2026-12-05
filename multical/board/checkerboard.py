from multical.board.board import Board
from pprint import pformat
from cached_property import cached_property
import cv2
import numpy as np
from .common import *

from structs.struct import struct, choose, subset
from multical.optimization.parameters import Parameters


class CheckerboardBoard(Parameters, Board):
  """ A plain checkerboard (chessboard) without markers.

  size is the number of squares (width, height), the board points are the
  (width - 1) x (height - 1) inner corners. A checkerboard has no ids, so only
  detections of the whole board are used. One dimension must be even and the
  other odd: such a board looks different when rotated by 180 degrees, so the
  corners of every detection can be numbered in the same order.
  """

  def __init__(self, size, square_length, subpix_region=5, adjusted_points=None):
    width, height = size
    assert width >= 3 and height >= 3,\
      f"checkerboard size {tuple(size)} needs at least 3x3 squares"
    assert (width + height) % 2 == 1,\
      f"checkerboard size {tuple(size)} is symmetric under a 180 degree rotation, "\
      "one dimension must be even and the other odd (e.g. 8x5)"

    self.size = tuple(size)
    self.square_length = square_length
    self.subpix_region = subpix_region

    self.adjusted_points = choose(adjusted_points, self.points)

  @property
  def corner_size(self):
    """ Number of inner corners (columns, rows) """
    width, height = self.size
    return (width - 1, height - 1)

  def export(self):
    return struct(
      type='checkerboard',
      size = self.size,
      square_length = self.square_length
    )

  def __eq__(self, other):
    return self.export() == other.export()

  @cached_property
  def points(self):
    cols, rows = self.corner_size
    x, y = np.meshgrid(np.arange(1, cols + 1), np.arange(1, rows + 1))
    points_2d = np.stack([x.ravel(), y.ravel()], axis=1) * self.square_length
    return np.concatenate([points_2d, np.zeros([points_2d.shape[0], 1])], axis=1)

  @property
  def num_points(self):
    return len(self.points)

  @property
  def ids(self):
    return np.arange(self.num_points)

  @cached_property
  def mesh(self):
    return grid_mesh(self.adjusted_points, self.size)

  @property
  def size_mm(self):
    square_length = int(self.square_length * 1000)
    return [dim * square_length for dim in self.size]


  def draw(self, pixels_mm=1, margin_mm=20):
    """ Draw the board with a black top left square, so that the first corner
    is the top left inner corner """
    square_length = int(self.square_length * 1000 * pixels_mm)
    margin = int(margin_mm * pixels_mm)
    width, height = self.size

    x, y = np.meshgrid(np.arange(width), np.arange(height))
    squares = np.where((x + y) % 2 == 0, 0, 255).astype(np.uint8)
    board = np.kron(squares, np.ones((square_length, square_length), dtype=np.uint8))

    return cv2.copyMakeBorder(board, margin, margin, margin, margin,
      cv2.BORDER_CONSTANT, value=255)


  def __str__(self):
      d = self.export()
      return "CheckerboardBoard " + pformat(d)

  def __repr__(self):
      return self.__str__()


  def detect(self, image):
    # CALIB_CB_EXHAUSTIVE is left out, it makes detection non-deterministic
    found, corners = cv2.findChessboardCornersSB(image, self.corner_size,
      flags=cv2.CALIB_CB_NORMALIZE_IMAGE)

    if not found: return empty_detection
    corners = corners.reshape(-1, 2)

    # The inner square next to the first corner is black and the one next to
    # the last corner is white, reverse the corners if the board was found the
    # other way around
    first, last = square_intensities(image, corners, self.corner_size)
    if first > last:
      corners = corners[::-1]

    detections = struct(corners = corners, ids = self.ids)
    return subpix_corners(image, detections, self.subpix_region)

  def has_min_detections(self, detections):
    return detections.ids.size == self.num_points

  def estimate_pose_points(self, camera, detections):
    return estimate_pose_points(self, camera, detections)


  @cached_property
  def params(self):
    return self.adjusted_points

  def with_params(self, params):
    return self.copy(adjusted_points = params)

  def copy(self, **k):
      d = self.__getstate__()
      d.update(k)
      return CheckerboardBoard(**d)

  def __getstate__(self):
    return subset(self.__dict__, ['size', 'adjusted_points', 'square_length',
      'subpix_region'])


def square_intensities(image, corners, corner_size):
  """ Mean image intensity at the centres of the inner squares next to the
  first and to the last of the detected corners """
  cols, _ = corner_size
  grid = corners.reshape(-1, cols, 2)

  def intensity(quad):
    centre = quad.reshape(-1, 2).mean(axis=0)
    patch = cv2.getRectSubPix(image, (3, 3), tuple(float(v) for v in centre))
    return patch.mean()

  return intensity(grid[:2, :2]), intensity(grid[-2:, -2:])
