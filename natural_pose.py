import math

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import rotate

from utils.geometry import angle_of_point, find_spherical_coordinates
from utils.image_transformer import translate


class NaturalPoseTransformer2D:
    def __init__(self, img):
        if img.ndim != 2:
            raise ValueError("Input image must be 2D")

        self.img = img

        # for linear search
        self.rotations = None
        self.orientation_energies = None


    def _find_centroid(self, img=None):
        if img is None: img = self.img
        rows, cols = img.shape
        r_sum = 0
        c_sum = 0
        n = 0
        for r in range(rows):
            for c in range(cols):
                if img[r, c] == 0:
                    continue
                r_sum += r
                c_sum += c
                n += 1

        r_center = r_sum / n
        c_center = c_sum / n
        return r_center, c_center

    def _find_orientation_energy(self, translation, rotation_in_rad):
        return self._find_orientation_energy_grad(translation, rotation_in_rad)[0]

    def _find_orientation_energy_grad(self, translation, rotation_in_rad):
        img = self.img
        rows, cols = img.shape
        tr, tc = translation
        energy = 0
        grad = 0
        for r in range(rows):
            for c in range(cols):
                if img[r, c] == 0:
                    continue
                rr = r - tr
                cc = c - tc
                dist = (rr ** 2 + cc ** 2)
                angle_diff = angle_of_point(rr, cc) - rotation_in_rad

                e = 1 - math.cos(angle_diff)
                g = - math.sin(angle_diff)

                energy += dist * e
                grad += dist * g

        return energy, grad

    def _find_rotation_by_linear_search(self, translation, d=1):
        self.rotations = []
        self.orientation_energies = []
        min_energy = float('inf')
        min_energy_rotation = None
        rotation = 0
        while rotation < 360:
            rotation_in_rad = math.radians(rotation)
            e = self._find_orientation_energy(translation, rotation_in_rad)
            self.rotations.append(rotation)
            self.orientation_energies.append(e)

            if (
                    abs(e - min_energy) > 0.1 # if an object is symmetric in all direction, this ensures we don't rotate the image
                    and e < min_energy
            ):
                min_energy = e
                min_energy_rotation = rotation
            rotation += d

        return min_energy_rotation

    def _find_rotation_analytically(self, translation):
        img = self.img
        rows, cols = img.shape
        tr, tc = translation

        C = 0
        S = 0
        for r in range(rows):
            for c in range(cols):
                if img[r, c] == 0:
                    continue
                rr = r - tr
                cc = c - tc
                dist = (rr ** 2 + cc ** 2)
                angle = angle_of_point(rr, cc)
                C += dist * math.cos(angle)
                S += dist * math.sin(angle)
        return math.degrees(math.atan2(S, C))

    def _find_rotation(self):
        translation = self._find_centroid()
        # self._find_rotation_by_linear_search(translation)
        # return self.find_rotation_by_binary_search(translation)
        return self._find_rotation_analytically(translation)

    def find_natural_pose(self, center=(0, 0)):
        rotation = self._find_rotation()
        print('Rotation to be reference image: ', rotation)

        img = rotate(self.img, angle=-rotation, reshape=False)

        # TODO: I know the coordinate of the centroid before rotation
        # ? I don't need to traverse all the points of the centroid
        # I can do the transformation to the previous coordinate
        # In principle, this should give the new coordinate of centroid.
        # But this might not work because rotation in 3D is lossy - after rotation some points are lost.
        tr, tc = self._find_centroid(img)
        tr = -tr
        tc = -tc

        tr += center[0]
        tc += center[1]
        print('Translation to be reference image:', (tr, tc))

        img = translate(img, int(tr), int(tc))

        return img

    def plot_rotational_energy(self):
        if self.orientation_energies is None or self.rotations is None:
            translation = self._find_centroid()
            self._find_rotation_by_linear_search(translation)

        min_i = np.argmin(self.orientation_energies)
        min_energy = self.orientation_energies[min_i]
        min_energy_rotation = self.rotations[min_i]
        print('Rotation by linear search:', min_energy_rotation)

        fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6))

        axes[0].imshow(self.img)

        axes[1].plot(self.rotations, self.orientation_energies)
        axes[1].set_xlabel("Rotation")
        axes[1].set_ylabel("Rotational Energy")
        axes[1].scatter([min_energy_rotation], [min_energy], color='orange')

        plt.show()

def find_natural_pose(img, center=None):
    if img.ndim == 2:
        if center is None:
            center = (img.shape[0] // 2, img.shape[1] // 2)
        return NaturalPoseTransformer2D(img).find_natural_pose(center)
    else:
        raise Exception(f"Not implemented for {img.ndim}D objects")

def plot_orientation_energy(img):
    if img.ndim == 2:
        NaturalPoseTransformer2D(img).plot_rotational_energy()
    else:
        raise Exception(f"Not implemented for {img.ndim}D objects")