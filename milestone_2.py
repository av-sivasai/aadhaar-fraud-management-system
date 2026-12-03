"""Milestone 2: Batch OCR extraction and Aadhaar field validation using Tesseract."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import cv2
import pandas as pd

try:
    import pytesseract
except ImportError:
    pytesseract = None  # type: ignore[assignment]

from aadhaar_utils import extract_aadhaar_fields, format_uid
from config import DEFAULT_OCR_CSV_PATH, DEFAULT_RAW_DATA_DIR, configure_tesseract

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run_batch_ocr(input_dir: Path, output_csv: Path, limit: int = 200) -> pd.DataFrame:
    """Run Tesseract OCR on Aadhaar images and export structured validation results to CSV."""
    if pytesseract is None:
        raise ImportError("pytesseract is required for Milestone 2. Run: pip install -r requirements.txt")

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_dir}. "
            "Place Aadhaar images there or pass --input-dir."
        )

    tesseract_cmd = configure_tesseract(pytesseract)
    if tesseract_cmd:
        print(f"Using Tesseract binary: {tesseract_cmd}")

    image_files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )[:limit]

    if not image_files:
        raise ValueError(f"No supported images found in {input_dir}")

    results: List[Dict[str, object]] = []
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray)
        fields = extract_aadhaar_fields(text)

        is_valid = bool(fields.primary_uid and (fields.dob or fields.keyword_matched))
        results.append(
            {
                "file": img_path.name,
                "name": fields.extracted_name or "",
                "uid": format_uid(fields.primary_uid) if fields.primary_uid else "",
                "verhoeff_valid": fields.verhoeff_valid,
                "dob": fields.dob or "",
                "gender": fields.gender or "",
                "keyword_matched": fields.keyword_matched,
                "valid": is_valid,
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 2: Batch OCR validation for Aadhaar images.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_RAW_DATA_DIR, help="Directory with Aadhaar images")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OCR_CSV_PATH, help="Output CSV path")
    parser.add_argument("--limit", type=int, default=200, help="Maximum number of images to process")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("Starting OCR processing...")
    df = run_batch_ocr(args.input_dir, args.output_csv, limit=args.limit)
    print(f"OCR completed! Processed {len(df)} images. Results saved to {args.output_csv}")


if __name__ == "__main__":
    main()
