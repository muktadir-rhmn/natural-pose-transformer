import matplotlib.pyplot as plt
from scipy.ndimage import rotate

from natural_pose import find_natural_pose
from shapes_2d import *
from utils.image_transformer import translate


def main():
    fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(8, 8))

    # img, center = circle_array(10, padding=5)

    # img, center = half_moon_array(10, 5, padding=20)
    # translation1 = (5, 5)
    # translation2 = (-5, 5)

    img = circle_with_triangle()
    translation1 = (15, 15)
    translation2 = (-20, -15)

    reference_image = find_natural_pose(img)
    axes[0, 0].imshow(img)
    axes[0, 0].set_title("Original Pose")
    axes[0, 1].imshow(reference_image)
    axes[0, 1].set_title("Natural Pose")

    # print("# of foreground in Original image: ", count_foreground(img))

    img1 = translate(img, translation1[0], translation1[1])
    img1 = rotate(img1, angle=45, reshape=False)
    # print("# of foreground in rotated image: ", count_foreground(img1))
    reference_image = find_natural_pose(img1)

    axes[1, 0].imshow(img1)
    axes[1, 1].imshow(reference_image)

    img2 = translate(img, translation2[0], translation2[1])
    img2 = rotate(img2, angle=90, reshape=False)
    reference_image = find_natural_pose(img2)

    axes[2, 0].imshow(img2)
    axes[2, 1].imshow(reference_image)

    fig.suptitle("Natural Pose Transform")
    plt.show()

main()
