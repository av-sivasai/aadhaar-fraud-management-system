# AI-Powered Fraud Management System for UID (Aadhaar)

An intelligent document verification web application built with **Python**, **Streamlit**, **OpenCV**, **PyTesseract**, **Pandas**, and **ReportLab** to detect fraudulent or invalid Aadhaar cards.

## Features

- **Flexible Input**: Upload an Aadhaar image (`JPG`, `JPEG`, `PNG`) or capture one live via webcam.
- **Multi-Check Computer Vision & OCR Pipeline**:
  - **Face Detection**: Haar Cascade Classifier (`haarcascade_frontalface_default.xml`)
  - **QR Code Detection**: OpenCV `QRCodeDetector` with contrast equalization
  - **Logo Verification**: HSV color-signature check for Aadhaar branding
  - **OCR Extraction & Validation**: PyTesseract + Tesseract OCR for 12-digit UID, Verhoeff checksum indicator, DOB/YOB, gender, cardholder name, and official keywords
  - **Document Quality Analysis**: Sharpness (Laplacian variance), Canny edge density, and brightness
- **4-Category Classification**:
  - `Genuine Aadhaar`
  - `Fake Aadhaar`
  - `Possible Aadhaar`
  - `Not an Aadhaar`
- **History & Reports**: Session verification log with downloadable **CSV** and **PDF** reports.

## Project Structure

- `milestone_4.py` — Interactive Streamlit web application (main entry point)
- `config.py` — Portable project paths & Tesseract OCR auto-discovery (no hardcoded local paths)
- `aadhaar_utils.py` — Aadhaar OCR field parsing, Verhoeff checksum validation, and UID masking
- `Image_augmentation.py` — Configurable dataset preprocessing & augmentation pipeline (`data/raw` -> `data/processed`)
- `milestone_1.py` — Standardized dataset preparation script
- `milestone_2.py` — Batch OCR extraction script (`outputs/ocr_results.csv`)
- `milestone_3.py` — PyTorch CNN classifier training script (`outputs/aadhaar_fraud_cnn.pth`)
- `haarcascade_frontalface_default.xml` — Haar Cascade model for face detection
- `requirements.txt` & `packages.txt` — Python and system dependencies for local & Streamlit Community Cloud deployment

## Local Setup (VS Code / Windows)

1. Install Python 3.10+ and [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki).
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run milestone_4.py
   ```
4. *(Optional)* If Tesseract is installed in a custom directory, set `TESSERACT_CMD`:
   ```powershell
   $env:TESSERACT_CMD="C:\Program Files\Tesseract-OCR\tesseract.exe"
   ```

## Running Training / Batch Scripts (Optional)

Place sample raw images inside `data/raw/` (or pass `--input-dir`):

```bash
python milestone_1.py --input-dir data/raw --output-dir data/processed
python milestone_2.py --input-dir data/raw --output-csv outputs/ocr_results.csv
python milestone_3.py --data-dir data/processed --model-out outputs/aadhaar_fraud_cnn.pth
```

## Deploying to Streamlit Community Cloud

Push the repository to GitHub and deploy `milestone_4.py` as the main file. `requirements.txt` installs the Python packages and `packages.txt` installs `tesseract-ocr`.
