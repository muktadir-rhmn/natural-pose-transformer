from scipy.ndimage import affine_transform
from scipy.spatial.transform import Rotation
from scipy.ndimage import shift
from scipy.ndimage import rotate as scipy_rotate

import numpy as np

def _rotate_3d(image_array, angle_in_deg, axis='z'):
    if axis == '0':
        axis = 'x'
    elif axis == '1':
        axis = 'y'
    elif axis == '2':
        axis = 'z'
    elif axis not in ['x', 'y', 'z']:
        raise Exception('Invalid axis. Must be "x", "y", or "z" or 0, 1, 2.')

    r = Rotation.from_euler(axis, angle_in_deg, degrees=True)
    rot_matrix = r.as_matrix()

    # 2. Shift center to (0,0,0) before rotating
    center = np.array(image_array.shape) / 2.0

    # affine_transform uses the inverse mapping: output = matrix * (input - offset)
    # To rotate around center: x' = R(x - c) + c => x = R^-1(x' - c) + c
    inv_rot = rot_matrix.T  # Inverse of rotation is transpose
    offset = center - inv_rot @ center

    # 3. Apply transformation
    return affine_transform(
        image_array,
        matrix=inv_rot,
        offset=offset,
        order=1,  # Linear interpolation
        mode='constant',
        cval=0.0
    )

def _rotate_2d(image_array, angle_in_deg):
    return scipy_rotate(image_array, angle=angle_in_deg, reshape=False, order=1, mode='constant', cval=0)

def rotate(image_array, angle_in_deg, axis='z'):
    if image_array.ndim == 2:
        return _rotate_2d(image_array, angle_in_deg)
    elif image_array.ndim == 3:
        return _rotate_3d(image_array, angle_in_deg, axis)
    else:
        raise Exception('Unsupported number of dimensions. Only 2D and 3D arrays are supported.')

def translate(image_array, tx, ty, tz=0):
    if image_array.ndim == 2:
        return shift(image_array, shift=(tx, ty), mode='constant', cval=0)
    elif image_array.ndim == 3:
        return shift(image_array, shift=(tx, ty, tz), mode='constant', cval=0)
    else:
        raise Exception('Unsupported number of dimensions. Only 2D and 3D arrays are supported.')