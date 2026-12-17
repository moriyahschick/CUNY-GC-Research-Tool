import cv2
import numpy as np
from .edge_detection import canny_edge_detection
from .visualization import draw_filtered_contours


def extract_contours(img_final_uint8):
    contours, hierarchy = cv2.findContours(img_final_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return contours, hierarchy


def draw_doors(image_path, contours):
    # Look for four sided door candidates that are taller than they are wide

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Filter contours based on their area
        if area > 300:
            approx = cv2.approxPolyDP(cnt, 0.009 * cv2.arcLength(cnt, True), True)

            # Check whether the approximated contour has four vertices
            if len(approx) == 4:
                # Use the bounding rectangle to check for an upright door
                _, _, w, h = cv2.boundingRect(approx)
                if h > w:
                    cv2.drawContours(image, [approx], 0, (253, 238, 0), 5)
    return image


def detect_doors(image_path, stages=None):
    img_final = canny_edge_detection(image_path, stages)
    img_final_uint8 = img_final.astype(np.uint8)
    contours, _ = extract_contours(img_final_uint8)
    image = draw_doors(image_path, contours)
    if stages is not None:
        stages.extend([img_final, draw_filtered_contours(image_path, contours), image])
    return image
