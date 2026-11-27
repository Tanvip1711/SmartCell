"""Step 2 - thresholding and morphology."""
import cv2


def segment(blurred_gray):
    """Otsu + adaptive thresholds and open/close morphology on the Otsu mask."""
    _, otsu = cv2.threshold(blurred_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        blurred_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 5
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opening = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel)
    morphology = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
    return {"otsu": otsu, "adaptive": adaptive, "opening": opening, "morphology": morphology}
