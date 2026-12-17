import cv2
import matplotlib.pyplot as plt


def show_pipeline(stages):
    titles = [
        "1. Original image", "2. Grayscale", "3. Gaussian smoothing",
        "4. Sobel gradient magnitude", "5. Non-maximum suppression", "6. Double thresholding",
        "7. Hysteresis", "8. Filtered contours", "9. Final door detection",
    ]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
    fig.canvas.manager.set_window_title("Door detection pipeline")
    for ax, image, title in zip(axes.flat, stages, titles):
        if image.ndim == 2:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(image)
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
    plt.show()


def draw_contours(image_path, contours):
    # First see all contours

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    for cnt in contours:
        cv2.drawContours(image, cnt, -1, (255, 0, 255), thickness = 2)
    return image


def draw_filtered_contours(image_path, contours):
    # Limit possible edges to those that form a polygon of area greater than 300 px

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Filter contours based on their area
        if area > 300:
            approx = cv2.approxPolyDP(cnt, 0.009 * cv2.arcLength(cnt, True), True)
            cv2.drawContours(image, cnt, -1, (255, 0, 255), thickness = 2)
    return image
