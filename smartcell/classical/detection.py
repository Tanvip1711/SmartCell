"""Step 3 - contour-based candidate cell detection and shape filtering.

Defaults reproduce Member 2's Day 5 evaluation filters.
"""
import math
from dataclasses import dataclass, asdict

import cv2

MIN_AREA = 100
MAX_AREA = 20000
MIN_SIDE = 5
MAX_ASPECT_RATIO = 5.0
MIN_CIRCULARITY = 0.05


@dataclass
class Candidate:
    x: int
    y: int
    w: int
    h: int
    area: float
    aspect_ratio: float
    circularity: float

    def as_dict(self):
        return asdict(self)


def get_candidates(mask, min_area=MIN_AREA, max_area=MAX_AREA, min_side=MIN_SIDE,
                   max_aspect=MAX_ASPECT_RATIO, min_circularity=MIN_CIRCULARITY):
    """Find external contours in a binary mask and keep those passing the shape filters."""
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w < min_side or h < min_side:
            continue
        aspect = max(w, h) / max(min(w, h), 1)
        perim = cv2.arcLength(c, True)
        circ = 4 * math.pi * area / (perim ** 2) if perim > 0 else 0.0
        if aspect > max_aspect or circ < min_circularity:
            continue
        out.append(Candidate(x, y, w, h, float(area), float(aspect), float(circ)))
    return out


def select_candidates(mask, **kwargs):
    """Try the mask and its inverse (cells may be dark-on-light or light-on-dark).

    Returns (selected_mask, candidates, polarity) where polarity is 'normal' or 'inverted'.
    """
    normal = get_candidates(mask, **kwargs)
    inv_mask = cv2.bitwise_not(mask)
    inverse = get_candidates(inv_mask, **kwargs)
    if len(inverse) > len(normal):
        return inv_mask, inverse, "inverted"
    return mask, normal, "normal"
