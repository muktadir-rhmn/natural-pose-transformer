import numpy as np
import matplotlib.pyplot as plt

def dice_score(pred, gt, print_info=True):
    """Compute the Dice similarity coefficient for binary masks."""
    pred = pred > 0
    gt = gt > 0
    intersection = np.logical_and(pred, gt).sum()
    score = (2.0 * intersection) / (pred.sum() + gt.sum())
    if print_info:
        print(f"Prediction foreground points: {pred.sum()}, Groundtruth foreground points: {gt.sum()}")
        print(f"Intersection: {intersection}")
        print(f"Dice score: {score}")
    return score

def scatter_plot(points, label=None):
    xs = []
    ys = []
    for r, c in points:
        xs.append(c)
        ys.append(r)
    if label is not None:
        plt.scatter(xs, ys, label=label)
    else:
        plt.scatter(xs, ys)

def print_image(image):
    rows, cols = image.shape
    for r in range(rows):
        for c in range(cols):
            print('(', r, c, np.int8(image[r, c]), ')', end=" ")
        print()
    print()