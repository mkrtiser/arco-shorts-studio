"""Small CPU-only body/hand detector for concert soloist selection.

Uses the official OpenCV Zoo MediaPipe ONNX models. Pre/postprocessing follows
the model interfaces documented in opencv/opencv_zoo (Apache-2.0). No cloud
service, PyTorch installation, or face-name database is involved.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def pose_evidence(points: np.ndarray) -> dict[str, float]:
    """Standing legs AND a violin-playing arm position, not just a tall box.

    A conductor also stands. A violinist's fingerboard wrist is near the chin,
    to image-right of the head; a seated orchestral player has bent/hidden legs.
    Scores are evidence, not a claim of certain identity.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.shape[0] < 33 or points.shape[1] < 5:
        return {"standing": 0.0, "violin": 0.0, "soloist": 0.0}
    visible = np.minimum(points[:, 3], points[:, 4])
    head = points[0, :2]
    shoulders = np.mean(points[[11, 12], :2], axis=0)
    hips = np.mean(points[[23, 24], :2], axis=0)
    torso = max(8.0, float(np.linalg.norm(hips - shoulders)))
    upright = float(np.clip((hips[1] - shoulders[1]) / torso, 0.0, 1.0))
    leg_scores = []
    for hip, knee, ankle in ((23, 25, 27), (24, 26, 28)):
        upper = points[hip, :2] - points[knee, :2]
        lower = points[ankle, :2] - points[knee, :2]
        cosine = float(np.dot(upper, lower)) / max(1e-6, float(np.linalg.norm(upper) * np.linalg.norm(lower)))
        straight = float(np.clip((-cosine - 0.15) / 0.80, 0.0, 1.0))
        vertical = float(np.clip((points[ankle, 1] - points[hip, 1]) / (torso * 1.55), 0.0, 1.0))
        reliable = float(min(visible[hip], visible[knee], visible[ankle]))
        leg_scores.append(reliable * (0.65 * straight + 0.35 * vertical))
    standing = upright * max(leg_scores)
    wrists = points[[15, 16], :2]
    hand_scores = []
    for index, wrist in zip((15, 16), wrists):
        relative = (wrist - head) / torso
        near_chin = float(np.exp(-0.5 * ((relative[1] - 0.38) / 0.48) ** 2))
        fingerboard_side = float(np.exp(-0.5 * ((relative[0] - 0.65) / 0.60) ** 2))
        hand_scores.append(near_chin * fingerboard_side * float(visible[index]))
    # At least one playing wrist should reach shoulder/chin height, not hang
    # below the waist. The other may move down with the bow.
    violin = max(hand_scores) * float(np.clip((hips[1] - min(wrists[:, 1])) / torso, 0.0, 1.0))
    front = float(min(visible[0], max(visible[2], visible[5])))
    violin *= 0.35 + 0.65 * front
    return {"standing": standing, "violin": violin,
            "soloist": standing * violin}


class BodyDetector:
    """BlazePose person proposals plus 33-point pose, sparsely sampled."""

    def __init__(self, models: Path | None = None):
        import cv2
        models = models or Path(__file__).resolve().parent.parent / "models"
        self.detector = cv2.dnn.readNet(str(models / "person_detection_mediapipe_2023mar.onnx"))
        self.pose = cv2.dnn.readNet(str(models / "pose_estimation_mediapipe_2023mar.onnx"))
        # Strides 8, 16, and three merged stride-32 layers: 2254 anchors.
        self.anchors = np.asarray([
            ((x + 0.5) / grid, (y + 0.5) / grid)
            for grid, repeats in ((28, 2), (14, 2), (7, 6))
            for y in range(grid) for x in range(grid) for _ in range(repeats)
        ], dtype=np.float32)

    def _people(self, image: np.ndarray) -> list[np.ndarray]:
        import cv2
        height, width = image.shape[:2]
        ratio = 224.0 / max(height, width)
        resized = cv2.resize(image, (max(1, int(width * ratio)), max(1, int(height * ratio))))
        blob = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        pad_x, pad_y = (224 - blob.shape[1]) // 2, (224 - blob.shape[0]) // 2
        blob = cv2.copyMakeBorder(blob, pad_y, 224 - blob.shape[0] - pad_y,
                                 pad_x, 224 - blob.shape[1] - pad_x, cv2.BORDER_CONSTANT, value=0)
        self.detector.setInput(blob.transpose(2, 0, 1)[None])
        outputs = self.detector.forward(self.detector.getUnconnectedOutLayersNames())
        boxes_raw = next(value[0] for value in outputs if value.shape[-1] == 12)
        logits = next(value[0, :, 0] for value in outputs if value.shape[-1] == 1)
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
        keep = np.flatnonzero(scores > 0.35)
        if not keep.size:
            return []
        offsets = np.asarray([pad_x, pad_y], dtype=np.float32) / ratio
        centres = (boxes_raw[keep, :2] / 224.0 + self.anchors[keep]) / ratio * 224.0 - offsets
        sizes = boxes_raw[keep, 2:4] / ratio
        xywh = np.column_stack((centres - sizes / 2.0, sizes))
        selected = cv2.dnn.NMSBoxes(xywh.tolist(), scores[keep].tolist(), 0.35, 0.30)
        people = []
        for selection in np.asarray(selected).flatten():
            index = keep[int(selection)]
            keypoints = (boxes_raw[index, 4:].reshape(4, 2) / 224.0 + self.anchors[index]) / ratio * 224.0 - offsets
            people.append(np.concatenate((keypoints.flatten(), [scores[index]])))
        return people

    def _landmarks(self, image: np.ndarray, person: np.ndarray) -> tuple[np.ndarray, float] | None:
        import cv2
        hip, top = person[:4].reshape(2, 2).copy()
        radius = float(np.linalg.norm(hip - top))
        if radius < 12 or radius > max(image.shape[:2]) * 1.8:
            return None
        left, upper = np.floor(hip - radius).astype(int)
        size = max(2, int(np.ceil(radius * 2)))
        # Warp directly into the square pose input; do not allocate a giant
        # padded image when a partially visible person extends off-screen.
        radians = np.pi / 2.0 - np.arctan2(-(top[1] - hip[1]), top[0] - hip[0])
        angle = float(np.rad2deg(radians))
        scale = 256.0 / size
        transform = cv2.getRotationMatrix2D(tuple(hip.astype(float)), angle, scale)
        transform[:, 2] += np.asarray([128.0, 128.0]) - hip
        crop = cv2.warpAffine(image, transform, (256, 256), flags=cv2.INTER_LINEAR)
        blob = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)[None] / 255.0
        self.pose.setInput(blob)
        outputs = self.pose.forward(self.pose.getUnconnectedOutLayersNames())
        raw = next(value for value in outputs if value.size == 195).reshape(39, 5).copy()
        confidence = float(next(value for value in outputs if value.size == 1).flat[0])
        if confidence < 0.50:
            return None
        raw[:, 3:] = 1.0 / (1.0 + np.exp(-np.clip(raw[:, 3:], -50, 50)))
        inverse = cv2.invertAffineTransform(transform)
        raw[:, :2] = raw[:, :2] @ inverse[:, :2].T + inverse[:, 2]
        raw[:, 2] /= scale
        return raw, confidence

    def detect(self, image: np.ndarray) -> list[dict]:
        """Tiling preserves small standing bodies in an orchestra-wide shot."""
        import cv2
        height, width = image.shape[:2]
        proposals: list[np.ndarray] = []
        tiles = [(0, width)]
        if width / max(1, height) > 1.4:
            tile_width = min(width, int(height * 1.05))
            tiles += [(0, tile_width), ((width - tile_width) // 2, (width + tile_width) // 2),
                      (width - tile_width, width)]
        for left, right in tiles:
            for person in self._people(image[:, left:right]):
                person[:8:2] += left
                if any(np.linalg.norm(person[:2] - previous[:2]) < height * 0.08
                       for previous in proposals):
                    continue
                proposals.append(person)
        results = []
        for person in sorted(proposals, key=lambda value: -value[-1])[:10]:
            result = self._landmarks(image, person)
            if result is None:
                continue
            points, confidence = result
            evidence = pose_evidence(points)
            head = np.mean(points[[0, 2, 5], :2], axis=0)
            shoulders = np.mean(points[[11, 12], :2], axis=0)
            hips = np.mean(points[[23, 24], :2], axis=0)
            torso = max(8.0, float(np.linalg.norm(hips - shoulders)))
            # Landmark ownership is explicit: never use another person's hands.
            wrists = points[[15, 16], :2]
            reliable = np.minimum(points[[15, 16], 3], points[[15, 16], 4]) > 0.35
            hands = wrists[reliable]
            results.append({"points": points, "confidence": confidence, **evidence,
                            "x": float(head[0] / width), "y": float(head[1] / height),
                            "width": float(np.clip(torso * 0.40 / width, 0.012, 0.3)),
                            "hands": (hands / [width, height]).tolist(),
                            "torso": torso / height})
        return results
