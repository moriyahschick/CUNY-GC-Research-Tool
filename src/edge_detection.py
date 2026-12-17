import matplotlib.image as mpimg
import numpy as np
from scipy.ndimage import convolve
from collections import deque

# Convert the RGB image to grayscale using weighted color channels so that Canny edge detection operates on a single intensity channel

def rgb2gray(rgb):
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b

    return gray


# 1. Noise Reduction
# Generate a Gaussian kernel for smoothing the image and reducing noise

def gaussian_kernel(size, sigma=1):
    size = int(size) // 2
    x, y = np.mgrid[-size:size+1, -size:size+1]
    normal = 1 / (2.0 * np.pi * sigma**2)
    g =  np.exp(-((x**2 + y**2) / (2.0*sigma**2))) * normal
    return g


# 2. Gradient Calculation
# The Gradient calculation step detects the edge intensity and direction by calculating the gradient of the image using edge detection operators

def sobel_filters(img):
    Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
    Ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], np.float32)

    Ix = convolve(img, Kx)
    Iy = convolve(img, Ky)

    G = np.hypot(Ix, Iy)
    max_gradient = G.max()

    # Skip normalization if the image has no intensity gradients to avoid division by zero
    # (Use isclose() to treat negligible gradients as zero to prevent division by zero and amplification of floating-point rounding errors)
    if np.isclose(max_gradient, 0):
        G.fill(0)
    
    else:
        # Normalize the gradient magnitudes to the range 0-255
        G = G / max_gradient * 255

    theta = np.arctan2(Iy, Ix)
    return (G, theta)


# 3. Non-Maximum Suppression
# Thin edges by retaining local maxima of the gradient magnitude along the gradient direction

def non_max_suppression(img, D):
    if img.shape != D.shape:
        raise ValueError("Gradient magnitude and direction matrices must have the same shape.")

    M, N = img.shape
    Z = np.zeros((M, N), dtype=np.int32)

    angle = D * 180. / np.pi
    angle[angle < 0] += 180

    # Process only interior pixels so that all neighboring pixels are within the image boundaries
    for i in range(1, M-1):
        for j in range(1, N-1):
            q = 255
            r = 255

            # Quantize the gradient direction into four orientations and select the two neighboring pixels along that direction to compare

            # 0 degrees - compare horizontal neighbors
            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                q = img[i, j+1]
                r = img[i, j-1]
            # 45 degrees - compare the lower-left and upper-right neighbors
            elif (22.5 <= angle[i, j] < 67.5):
                q = img[i+1, j-1]
                r = img[i-1, j+1]
            # 90 degrees - compare vertical neighbors
            elif (67.5 <= angle[i, j] < 112.5):
                q = img[i+1, j]
                r = img[i-1, j]
            # 135 degrees - compare the upper-left and lower-right neighbors
            elif (112.5 <= angle[i, j] < 157.5):
                q = img[i-1, j-1]
                r = img[i+1, j+1]

            if (img[i, j] >= q) and (img[i, j] >= r):
                Z[i, j] = img[i, j]
            else:
                Z[i, j] = 0

    return Z


# 4. Double Threshold
# Classify pixels as strong edges, weak edges, or non-edges based on their gradient magnitudes

def threshold(img, high_threshold_ratio=0.09, low_threshold_ratio=0.05):
    M, N = img.shape
    res = np.zeros((M, N), dtype=np.int32)

    # Calculate the high threshold relative to the maximum gradient magnitude and the low threshold relative to the high threshold
    highThreshold = img.max() * high_threshold_ratio
    lowThreshold = highThreshold * low_threshold_ratio

    # If there are no intensity gradients, return an empty edge map
    if highThreshold == 0:
        return res

    weak = np.int32(75)
    strong = np.int32(255)

    strong_i, strong_j = np.where(img >= highThreshold)
    weak_i, weak_j = np.where((img < highThreshold) & (img >= lowThreshold))

    res[strong_i, strong_j] = strong
    res[weak_i, weak_j] = weak

    return (res)


# 5. Edge Tracking by Hysteresis
# Use breadth-first search (BFS) to retain weak edge pixels connected to strong edges through eight-connected paths

def hysteresis(img):
    M, N = img.shape
    weak = 75
    strong = 255

    # Initialize an empty queue
    queue = deque()

    # Add coordinates of all strong pixels to the queue
    for i in range(M):
        for j in range(N):
            if img[i, j] == strong:
                queue.append((i, j))

    # Process the queue
    while queue:
        i, j = queue.popleft()

        # Check the eight neighboring pixels
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:

                # Skip the current pixel
                if di == 0 and dj == 0:
                    continue

                ni, nj = i + di, j + dj

                # Check image boundaries
                if 0 <= ni < M and 0 <= nj < N:

                    # Promote weak pixels connected to strong pixels
                    if img[ni, nj] == weak:
                        img[ni, nj] = strong
                        queue.append((ni, nj))

    # Set all remaining weak pixels to zero
    img[img == weak] = 0

    return img


# Complete Canny Edge Detection Pipeline

def canny_edge_detection(image_path, stages=None):
    color_img = mpimg.imread(image_path)
    img = rgb2gray(color_img)
    kernel_size = 5
    sigma = 1
    smoothed_img = convolve(img, gaussian_kernel(kernel_size, sigma))
    gradient_mag, gradient_dir = sobel_filters(smoothed_img)
    non_max_img = non_max_suppression(gradient_mag, gradient_dir)
    threshold_img = threshold(non_max_img)
    if stages is not None:
        # Preserve the thresholded image before hysteresis modifies it in place
        stages.extend([color_img, img, smoothed_img, gradient_mag, non_max_img, threshold_img.copy()])
    img_final = hysteresis(threshold_img)
    return img_final
