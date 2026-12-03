# OpenCV tracking models

Run `python tools/fetch_models.py` from the project root to download the
weights. Each file is checked against the official SHA-256; `--check` verifies
an existing installation offline. The weights are not stored in Git.

The ONNX files come from the official OpenCV Model Zoo:

- `face_detection_yunet_2023mar.onnx` — YuNet face detector, MIT license.
- `face_recognition_sface_2021dec.onnx` — SFace face recognizer, Apache 2.0 license.
- `person_detection_mediapipe_2023mar.onnx` — tiled person proposals, Apache 2.0.
- `pose_estimation_mediapipe_2023mar.onnx` — body/hand/leg landmarks, Apache 2.0.

The body models distinguish a standing violin-playing soloist from seated
orchestral players and a standing conductor. Pose evidence is sampled sparsely
and reused within the same source shot. A low-confidence unrelated face is not
used as a substitute for the soloist.

Person/pose preprocessing in `shorts_factory/performer.py` is a compact,
modified implementation of the OpenCV Zoo model interface; it adds tiling,
programmatic anchors, direct affine ROI extraction and violin-specific scoring.

Source: https://github.com/opencv/opencv_zoo/tree/main/models
