"""Download and verify the offline Real-ESRGAN x4plus ONNX model."""
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://huggingface.co/skillsafe-ai/realesrgan-x4plus/resolve/main/model.onnx"
EXPECTED_SHA256 = "4851ec156207d271f5328605d0582eeb851e656227da8aca093ced9e60789291"
TARGET = Path("models/realesrgan_x4plus.onnx")
MIN_BYTES = 60_000_000


def verify(path: Path) -> None:
    if not path.is_file() or path.stat().st_size < MIN_BYTES:
        raise RuntimeError(f"Real-ESRGAN model is missing or unexpectedly small: {path}")
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != EXPECTED_SHA256:
        raise RuntimeError(
            f"Real-ESRGAN model checksum mismatch: expected {EXPECTED_SHA256}, got {actual}"
        )


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        try:
            verify(TARGET)
            print(f"Verified existing Real-ESRGAN model: {TARGET}")
            return
        except RuntimeError:
            TARGET.unlink()

    temporary = TARGET.with_suffix(".onnx.download")
    request = Request(URL, headers={"User-Agent": "E-PIX-PRO-model-installer"})
    try:
        print("Downloading the offline Real-ESRGAN x4plus AI model...")
        with urlopen(request, timeout=300) as response, temporary.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
        verify(temporary)
        temporary.replace(TARGET)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f"Real-ESRGAN model ready and SHA-256 verified: {TARGET}")


if __name__ == "__main__":
    main()
