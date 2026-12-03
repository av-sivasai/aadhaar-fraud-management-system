"""Shared configuration and portable path utilities for the Aadhaar Fraud Management System."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional

import cv2

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
DEFAULT_RAW_DATA_DIR: Path = DATA_DIR / "raw"
DEFAULT_PROCESSED_DIR: Path = DATA_DIR / "processed"
DEFAULT_OUTPUT_DIR: Path = BASE_DIR / "outputs"
DEFAULT_MODEL_PATH: Path = DEFAULT_OUTPUT_DIR / "aadhaar_fraud_cnn.pth"
DEFAULT_OCR_CSV_PATH: Path = DEFAULT_OUTPUT_DIR / "ocr_results.csv"

LOCAL_HAARCASCADE_PATH: Path = BASE_DIR / "haarcascade_frontalface_default.xml"


def get_haarcascade_path() -> str:
    """Return the path to the frontal face Haar cascade XML file."""
    if LOCAL_HAARCASCADE_PATH.is_file():
        return str(LOCAL_HAARCASCADE_PATH)
    return str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")


def find_tesseract_cmd() -> Optional[str]:
    """Locate the Tesseract OCR executable across environment, PATH, and standard Windows paths."""
    env_cmd = os.environ.get("TESSERACT_CMD", "").strip()
    if env_cmd and Path(env_cmd).is_file():
        return env_cmd

    path_cmd = shutil.which("tesseract")
    if path_cmd:
        return path_cmd

    if os.name == "nt":
        candidates = [
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
            Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)

    return None


def configure_tesseract(pytesseract_module) -> Optional[str]:
    """Configure pytesseract.tesseract_cmd if a Tesseract binary is found."""
    cmd = find_tesseract_cmd()
    if cmd:
        pytesseract_module.pytesseract.tesseract_cmd = cmd
    return cmd
