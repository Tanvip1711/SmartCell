"""Step 1 - preprocessing (resize, grayscale, blur, CLAHE contrast enhancement)."""
import cv2

WORK_SIZE = 512


def preprocess(image_bgr, size=WORK_SIZE):
    """Return resized / gray / blurred / CLAHE-enhanced versions of a BGR image."""
    resized = cv2.resize(image_bgr, (size, size))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    l_ch, a_ch, b_ch = cv2.split(cv2.cvtColor(resized, cv2.COLOR_BGR2LAB))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    return {"resized": resized, "gray": gray, "blurred": blurred, "enhanced": enhanced}
