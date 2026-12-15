"""Download and verify the ONNX models used by C04 Traffic Agent."""
import argparse
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MODELS = {
    "visdrone.onnx": (
        "https://huggingface.co/EdgeFirst/visdrone-yolov8-det/resolve/main/640/onnx/visdrone-yolov8n-det-fp32-640.onnx",
        "9fcba665e90280a903e96decf7d527a48e550519c40817d4eb3923f86f53ca87",
    ),
    "yolox.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    ),
}


def checksum(path):
    with path.open("rb") as model:
        return file_digest(model, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-only", action="store_true", help="Only download the MP4 detector")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent / "models"
    directory.mkdir(exist_ok=True)
    for name, (url, expected) in MODELS.items():
        if args.video_only and name != "visdrone.onnx":
            continue
        target = directory / name
        if target.is_file() and checksum(target) == expected:
            print(f"{name}: already verified")
            continue
        with NamedTemporaryFile(dir=directory, delete=False) as temp:
            candidate = Path(temp.name)
        try:
            with urlopen(url, timeout=60) as response, candidate.open("wb") as output:
                copyfileobj(response, output)
            if checksum(candidate) != expected:
                raise ValueError(f"{name}: SHA-256 checksum did not match the expected model")
            candidate.replace(target)
            print(f"{name}: downloaded and verified")
        finally:
            candidate.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
