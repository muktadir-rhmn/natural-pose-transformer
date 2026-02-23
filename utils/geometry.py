import numpy as np
import math


def find_spherical_coordinates(x, y, z):
    """
    Converts Cartesian (x, y, z) to ISO Spherical (r, theta, phi).
    The physics convention.
    https://en.wikipedia.org/wiki/Spherical_coordinate_system

    r: radial distance
    theta: polar angle (inclination) from z-axis [0, pi]
    phi: azimuthal angle from x-axis [-pi, pi]
    """
    r = math.sqrt(x ** 2 + y ** 2 + z ** 2)
    if r == 0:
        return 0, 0, 0  # At the origin, theta and phi are undefined, but we can return 0
    theta = math.acos(z / r)
    phi = math.atan2(y, x)
    return r, math.degrees(theta), math.degrees(phi)

def find_polar_coordinates_2d(x, y):
    """
    Converts Cartesian coordinates (x, y) to polar coordinates (r, theta).
    Returns a tuple (r, theta) where r is the radius and theta is the angle in radians.
    """
    r = math.sqrt(x**2 + y**2)
    theta = math.atan2(y, x)
    return r, theta

def angle_of_point(x, y):
  """
  Calculates the angle of a point (x, y) relative to the origin and the positive x-axis.
  Returns the angle in radians.
  """
  # angle = math.degrees(math.atan2(y, x))
  # return (angle + 360) % 360
  return math.atan2(y, x)
