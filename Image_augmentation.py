"""Dataset preprocessing and image augmentation pipeline for Aadhaar fraud detection."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

from config import DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DATA_DIR

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def preprocess_gray(image_bgr: np.ndarray, target_size: Tuple[int, int] = (224, 224), apply_blur: bool = True) -> np.ndarray:
    """Convert BGR image to grayscale, resize, and optionally apply Gaussian denoising."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)
    if apply_blur:
        return cv2.GaussianBlur(resized, (3, 3), 0)
    return resized


def augment_image(
    image: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
    max_angle: float = 10.0,
    brightness_range: Tuple[float, float] = (0.7, 1.3),
    max_shift: int = 5,
    noise_std: float = 10.0,
) -> np.ndarray:
    """Apply random rotation, brightness scaling, translation, and Gaussian noise."""
    rows, cols = image.shape[:2]

    angle = rng.uniform(-max_angle, max_angle)
    rot_matrix = cv2.getRotationMatrix2D((cols / 2.0, rows / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(image, rot_matrix, (cols, rows), borderMode=cv2.BORDER_REPLICATE)

    alpha = rng.uniform(*brightness_range)
    bright = cv2.convertScaleAbs(rotated, alpha=alpha, beta=0)

    if max_shift > 0:
        tx = rng.randint(-max_shift, max_shift)
        ty = rng.randint(-max_shift, max_shift)
        shift_matrix = np.float32([[1, 0, tx], [0, 1, ty]])
        bright = cv2.warpAffine(bright, shift_matrix, (cols, rows), borderMode=cv2.BORDER_REPLICATE)

    if noise_std > 0:
        noise = np_rng.normal(0.0, noise_std, size=bright.shape)
        bright = np.clip(bright.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return bright


def generate_dataset(
    input_dir: Path,
    output_dir: Path,
    target_size: Tuple[int, int] = (224, 224),
    augmentations_per_image: int = 50,
    fraud_ratio: float = 0.2,
    apply_blur: bool = True,
    max_angle: float = 10.0,
    brightness_range: Tuple[float, float] = (0.7, 1.3),
    max_shift: int = 5,
    noise_std: float = 10.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Process all images in input_dir, save augmented copies to output_dir, and write metadata.csv."""
    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_dir}. "
            "Place source images there or pass --input-dir."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    image_files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not image_files:
        raise ValueError(f"No supported images found in {input_dir}")

    metadata: List[Dict[str, str]] = []

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        processed = preprocess_gray(img, target_size=target_size, apply_blur=apply_blur)
        base_name = img_path.stem

        orig_name = f"{base_name}_orig.jpg"
        cv2.imwrite(str(output_dir / orig_name), processed)
        metadata.append({"file_name": orig_name, "label": "genuine"})

        for idx in range(augmentations_per_image):
            aug_img = augment_image(
                processed,
                rng=rng,
                np_rng=np_rng,
                max_angle=max_angle,
                brightness_range=brightness_range,
                max_shift=max_shift,
                noise_std=noise_std,
            )
            aug_name = f"{base_name}_aug_{idx}.jpg"
            cv2.imwrite(str(output_dir / aug_name), aug_img)
            label = "fraud" if (fraud_ratio > 0 and rng.random() < fraud_ratio) else "genuine"
            metadata.append({"file_name": aug_name, "label": label})

    metadata_df = pd.DataFrame(metadata)
    metadata_df.to_csv(output_dir / "metadata.csv", index=False)
    return metadata_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess and augment Aadhaar card images.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_RAW_DATA_DIR, help="Source image directory")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PROCESSED_DIR, help="Processed output directory")
    parser.add_argument("--size", type=int, default=224, help="Square target image size")
    parser.add_argument("--augmentations", type=int, default=50, help="Augmented variants per source image")
    parser.add_argument("--fraud-ratio", type=float, default=0.2, help="Synthetic fraud label ratio (0.0-1.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Processing started: {args.input_dir} -> {args.output_dir}")
    df = generate_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        target_size=(args.size, args.size),
        augmentations_per_image=args.augmentations,
        fraud_ratio=args.fraud_ratio,
        seed=args.seed,
    )
    print(f"Completed successfully! Total images generated: {len(df)}")
    print(f"Metadata saved to: {args.output_dir / 'metadata.csv'}")


if __name__ == "__main__":
    main()
