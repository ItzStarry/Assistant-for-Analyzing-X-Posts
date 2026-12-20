"""Build an AstrBot plugin ZIP with main.py at the archive root."""
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
NAME = "astrbot_plugin_x_parser"
FILES = ("metadata.yaml", "_conf_schema.json", "requirements.txt",
         "__init__.py", "main.py", "links.py", "models.py", "storage.py", "api.py",
         "browser.py", "media.py", "embed.py", "hls.py", "pipeline.py", "delivery.py",
         "moderation.py", "screening.py", "ocr.py", "image-safety-classifier-xs.onnx",
         "LICENSE-image-safety-classifier-xs", "LICENSE-APACHE-SwiftFormer")


def build() -> Path:
    target = ROOT / "dist" / (NAME + ".zip")
    target.parent.mkdir(exist_ok=True)
    temp = target.with_suffix(".zip.tmp")
    with ZipFile(temp, "w") as archive:
        for filename in FILES:
            raw = (ROOT / filename).read_bytes()
            if filename.endswith(".py"):
                ast.parse(raw, filename)
            if filename.endswith(".json"):
                json.loads(raw)
            archive.writestr(ZipInfo(filename), raw, compress_type=ZIP_DEFLATED)
    temp.replace(target)
    return target


if __name__ == "__main__":
    package = build()
    print(package, hashlib.sha256(package.read_bytes()).hexdigest())
