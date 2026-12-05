"""Image classifier trained on the team's manual Dashcam verdicts."""

from pathlib import Path

import cv2
import numpy as np

from . import config


def extract_features(gray: np.ndarray) -> np.ndarray:
    gray = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
    gray = gray.astype(np.float32) / 255
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0) / 4
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1) / 4
    return np.concatenate([
        cv2.resize(channel, (24, 24), interpolation=cv2.INTER_AREA).ravel()
        for channel in (gray, np.abs(gx), np.abs(gy))
    ])


class VerdictClassifier:
    def __init__(self) -> None:
        path = Path(config.MODELS_DIR) / "motorcycle_dashcam_verdict_linear.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing verdict classifier weights: {path}")
        with np.load(path, allow_pickle=False) as weights:
            self.classes = weights["classes"].tolist()
            self.mean = weights["mean"]
            self.coef = weights["coef"]

    def predict(self, frame: np.ndarray) -> str:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scores = np.r_[extract_features(gray) - self.mean, 1.0] @ self.coef
        return self.classes[int(np.argmax(scores))]
