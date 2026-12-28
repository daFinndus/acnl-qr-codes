import argparse
from pathlib import Path

import cv2
import numpy as np


def process_image(input_path: Path):
    image = cv2.imread(str(input_path))

    if image is None:
        raise ValueError(f"Could not load image: {input_path}")

    # This whole detector just detects the QR code on it's fckn own
    detector = cv2.QRCodeDetector()
    found, points = detector.detect(image)

    if not found:
        raise ValueError("No QR code detected!")

    # For some reason this is nested
    # The first value are the four coords of the QR code
    points = points[0].astype(np.float32)

    # Nintendo 3DS top screen resolution
    output_width = 640
    output_height = 480

    # QR code dimensions and position
    qr_size = 180
    margin = 150

    # Perspective correction
    # This is basically a QR sized rect
    target = np.array(
        [[0, 0], [qr_size - 1, 0], [qr_size - 1, qr_size - 1], [0, qr_size - 1]],
        dtype=np.float32,
    )

    # This will basically shrink the original QR code down to the target
    # It will use integer filtering
    matrix = cv2.getPerspectiveTransform(points, target)
    qr = cv2.warpPerspective(image, matrix, (qr_size, qr_size), flags=cv2.INTER_NEAREST)

    # White 3DS canvas
    output = np.full((output_height, output_width, 3), 255, dtype=np.uint8)

    # Center QR code without stretching
    x = (output_width - qr_size) // 2
    y = (output_height - qr_size) // 2

    output[y : y + qr_size, x : x + qr_size] = qr

    # Save result under builds
    build_dir = Path(__file__).parent / "builds"
    build_dir.mkdir(exist_ok=True)

    output_path = build_dir / f"{input_path.stem}.png"
    cv2.imwrite(str(output_path), output)

    print(f"Saved: {output_path}")
    print(f"Resolution: {output_width}x{output_height}")


if __name__ == "__main__":
    description = "Prepare ACNL QR codes for Azahar on the AYN Thor."
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument("image", type=Path)

    args = parser.parse_args()
    process_image(args.image)
