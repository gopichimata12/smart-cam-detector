import cv2
from typing import List, Dict
import numpy as np

def draw_boxes(frame: np.ndarray, detections: np.ndarray, labels: Dict[int, str]) -> np.ndarray:
    """
    Draw bounding boxes and labels on the frame.
    detections: numpy array with shape (N, 6) [x1, y1, x2, y2, confidence, class]
    labels: dict mapping class id to class name
    """
    for *box, conf, cls in detections:
        x1, y1, x2, y2 = map(int, box)
        cls = int(cls)
        label = labels[cls]
        color = (0, 255, 0)  # Green box

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), color, -1)
        cv2.putText(frame, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    return frame

def count_objects(detections: np.ndarray, labels: Dict[int, str]) -> Dict[str, int]:
    """
    Count number of detected objects per class.
    """
    counts = {}
    for *_, cls in detections:
        cls = int(cls)
        label = labels[cls]
        counts[label] = counts.get(label, 0) + 1
    return counts
