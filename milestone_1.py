"""Milestone 1: Standardized image preprocessing and light augmentation pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from config import DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DATA_DIR
from Image_augmentation import generate_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 1: Prepare standardized Aadhaar image dataset.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_RAW_DATA_DIR, help="Raw input image folder")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PROCESSED_DIR, help="Processed output folder")
    parser.add_argument("--augmentations", type=int, default=5, help="Light augmentations per image")
    parser.add_argument("--size", type=int, default=224, help="Output image width and height")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Milestone 1 processing: {args.input_dir} -> {args.output_dir}")
    df = generate_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        target_size=(args.size, args.size),
        augmentations_per_image=args.augmentations,
        fraud_ratio=0.0,
        apply_blur=False,
        max_angle=5.0,
        brightness_range=(0.9, 1.1),
        max_shift=5,
        noise_std=0.0,
    )
    print(f"Completed successfully! Total images generated: {len(df)}")


if __name__ == "__main__":
    main()
