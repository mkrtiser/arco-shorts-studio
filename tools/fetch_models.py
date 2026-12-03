"""Install the OpenCV Zoo model weights needed for Arco's best framing."""
import argparse
from hashlib import file_digest, sha256
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
BASE_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
# Sizes and SHA-256s from the upstream Git LFS pointers. Check both so a
# truncated file, a pointer, or a changed upstream model is never installed.
MODELS = (
    ("face_detection_yunet", "face_detection_yunet_2023mar.onnx", 232589,
     "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    ("face_recognition_sface", "face_recognition_sface_2021dec.onnx", 38696353,
     "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
    ("person_detection_mediapipe", "person_detection_mediapipe_2023mar.onnx", 11990159,
     "47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f"),
    ("pose_estimation_mediapipe", "pose_estimation_mediapipe_2023mar.onnx", 5557238,
     "9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f"),
)


def install_model(directory: str, filename: str, size: int, expected: str, check_only: bool) -> None:
    path = MODELS_DIR / filename
    if path.exists():
        with path.open("rb") as existing:
            if path.stat().st_size == size and file_digest(existing, "sha256").hexdigest() == expected:
                print(f"OK: {filename}")
                return
        raise ValueError(f"{filename} differs from the official model; local file kept. Move it aside to reinstall.")
    if check_only:
        raise ValueError(f"Missing: {filename}")

    print(f"Downloading {filename} from OpenCV Model Zoo...", flush=True)
    digest = sha256()
    count = 0
    temp = None
    try:
        with urlopen(f"{BASE_URL}/{directory}/{filename}", timeout=45) as response:
            with NamedTemporaryFile(dir=MODELS_DIR, suffix=".onnx.part", delete=False) as output:
                temp = Path(output.name)
                while chunk := response.read(256 * 1024):
                    count += len(chunk)
                    if count > size:
                        raise ValueError(f"Unexpected length for {filename}")
                    digest.update(chunk)
                    output.write(chunk)
        if count != size or digest.hexdigest() != expected:
            raise ValueError(f"OpenCV Model Zoo checksum mismatch: {filename}")
        temp.replace(path)
        print(f"OK: {filename}")
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify installed weights without downloading.")
    options = parser.parse_args()
    errors = 0
    for model in MODELS:
        try:
            install_model(*model, check_only=options.check)
        except (OSError, ValueError) as exc:
            errors += 1
            print(str(exc), file=sys.stderr)
    return int(errors != 0)


if __name__ == "__main__":
    raise SystemExit(main())
