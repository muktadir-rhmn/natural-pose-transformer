import numpy as np
def half_moon_array(R=20, r=14, offset=8, padding=5):
    """
    R      : radius of big circle
    r      : radius of small circle (cutout)
    offset : horizontal shift of small circle
    """
    size = 2 * R + 1 + padding
    img = np.zeros((size, size), dtype=np.uint8)

    cy = cx = size // 2  # center of big circle

    Y, X = np.ogrid[:size, :size]

    big_circle = (Y - cy) ** 2 + (X - cx) ** 2 <= R ** 2
    small_circle = (Y - cy) ** 2 + (X - (cx + offset)) ** 2 <= r ** 2

    img[big_circle & ~small_circle] = 1

    return img, (cy, cx)

def circle_array(radius, center=None, padding=2):
    r = radius
    size = 2 * r + 1 + padding
    img = np.zeros((size, size), dtype=np.uint8)

    if center is None:
        cy = cx = size // 2
    else:
        cy, cx = center

    Y, X = np.ogrid[:size, :size]
    mask = (Y - cy)**2 + (X - cx)**2 <= r**2
    img[mask] = 1

    return img, (cy, cx)


def two_circles_array(r1, r2, center1, center2, padding=5):
    # Determine array size large enough to hold both circles
    max_y = max(center1[0] + r1, center2[0] + r2)
    max_x = max(center1[1] + r1, center2[1] + r2)
    min_y = min(center1[0] - r1, center2[0] - r2)
    min_x = min(center1[1] - r1, center2[1] - r2)

    H = max_y - min_y + 1 + padding
    W = max_x - min_x + 1 + padding

    img = np.ones((H, W), dtype=np.uint8)

    # Shift centers so everything is positive-indexed
    c1y, c1x = center1[0] - min_y + padding//2, center1[1] - min_x + padding//2
    c2y, c2x = center2[0] - min_y + padding//2, center2[1] - min_x + padding//2

    Y, X = np.ogrid[:H, :W]

    mask1 = (Y - c1y)**2 + (X - c1x)**2 <= r1**2
    mask2 = (Y - c2y)**2 + (X - c2x)**2 <= r2**2

    img[mask1 | mask2] = 0

    return img, (c1y, c1x), (c2y, c2x)

import numpy as np

def circle_with_triangle(
    height=100,
    width=100,
    circle_center=(60, 50),
    circle_radius=20,
    triangle_height=20,
    triangle_base=30
):
    img = np.zeros((height, width), dtype=np.uint8)

    cy, cx = circle_center

    # ----- Filled circle -----
    y, x = np.ogrid[:height, :width]
    circle_mask = (x - cx)**2 + (y - cy)**2 <= circle_radius**2
    img[circle_mask] = 1

    # ----- Filled triangle -----
    top_y = cy - circle_radius - triangle_height
    base_y = cy - circle_radius
    half_base = triangle_base // 2

    for y in range(top_y, base_y + 1):
        t = (y - top_y) / triangle_height  # interpolation factor
        x_left = int(cx - half_base * t)
        x_right = int(cx + half_base * t)
        img[y, x_left:x_right + 1] = 1

    return img


def empty_circle(center, radius):
    center_y, center_x = center
    t = np.linspace(0, 2 * np.pi, 100)  # 100 points for a smooth circle
    x = center_x + radius * np.cos(t)
    y = center_y + radius * np.sin(t)
    return x, y