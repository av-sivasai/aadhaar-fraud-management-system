"""Milestone 4: Streamlit web application for AI-Powered Fraud Management System for UID (Aadhaar)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

try:
    import pytesseract
except ImportError:
    pytesseract = None  # type: ignore[assignment]

from aadhaar_utils import AadhaarFields, extract_aadhaar_fields, format_uid, mask_uid
from config import configure_tesseract, get_haarcascade_path

TESSERACT_PATH = configure_tesseract(pytesseract) if pytesseract is not None else None

st.set_page_config(
    page_title="Aadhaar Fraud Management System",
    page_icon="🪪",
    layout="wide",
)


@dataclass
class QualityReport:
    """Document image quality metrics."""

    status: str
    edge_density: float
    sharpness: float
    brightness: float


@st.cache_resource
def load_face_cascade() -> cv2.CascadeClassifier:
    """Load and cache the Haar Cascade frontal face classifier."""
    return cv2.CascadeClassifier(get_haarcascade_path())


def detect_face(img_rgb: np.ndarray) -> Tuple[np.ndarray, bool, int]:
    """Detect faces on the card image and draw bounding boxes."""
    annotated = img_rgb.copy()
    cascade = load_face_cascade()
    if cascade.empty():
        return annotated, False, 0

    gray = cv2.cvtColor(annotated, cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 83), 2)
        cv2.putText(
            annotated,
            "FACE",
            (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 83),
            2,
        )

    return annotated, len(faces) > 0, len(faces)


def detect_qr(img_rgb: np.ndarray) -> Tuple[np.ndarray, bool, str]:
    """Detect and decode QR codes on the document image."""
    annotated = img_rgb.copy()
    gray = cv2.cvtColor(annotated, cv2.COLOR_RGB2GRAY)
    detector = cv2.QRCodeDetector()

    for candidate in (gray, cv2.equalizeHist(gray)):
        data, bbox, _ = detector.detectAndDecode(candidate)
        if bbox is not None and len(bbox) > 0:
            pts = bbox[0].astype(int)
            for idx in range(len(pts)):
                pt1 = tuple(pts[idx])
                pt2 = tuple(pts[(idx + 1) % len(pts)])
                cv2.line(annotated, pt1, pt2, (33, 150, 243), 2)

            label_pos = (int(pts[0][0]), max(int(pts[0][1]) - 8, 18))
            cv2.putText(
                annotated,
                "QR CODE",
                label_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (33, 150, 243),
                2,
            )
            return annotated, True, data or ""

    return annotated, False, ""


def detect_logo(img_rgb: np.ndarray) -> bool:
    """Check for Aadhaar tricolor/emblem HSV color signature scaled by image area."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    total_pixels = max(img_rgb.shape[0] * img_rgb.shape[1], 1)

    # Saffron/orange band and green band characteristic of Aadhaar branding/emblem.
    orange_mask = cv2.inRange(hsv, np.array([5, 90, 90]), np.array([24, 255, 255]))
    green_mask = cv2.inRange(hsv, np.array([35, 60, 60]), np.array([85, 255, 255]))

    orange_ratio = float(np.count_nonzero(orange_mask)) / total_pixels
    green_ratio = float(np.count_nonzero(green_mask)) / total_pixels

    return orange_ratio > 0.002 and (orange_ratio + green_ratio) > 0.003


def run_ocr_verification(img_rgb: np.ndarray) -> Tuple[AadhaarFields, Optional[str]]:
    """Run multi-pass Tesseract OCR and parse Aadhaar fields."""
    if pytesseract is None:
        empty_fields = AadhaarFields(
            raw_text="",
            uids=[],
            primary_uid=None,
            verhoeff_valid=False,
            dob=None,
            gender=None,
            extracted_name=None,
            keyword_matched=False,
        )
        return empty_fields, "pytesseract is not installed. Run: pip install -r requirements.txt"

    try:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        enhanced = cv2.convertScaleAbs(gray, alpha=1.4, beta=0)
        denoised = cv2.GaussianBlur(enhanced, (3, 3), 0)
        adaptive = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            15,
            4,
        )

        text_enhanced = pytesseract.image_to_string(enhanced)
        text_adaptive = pytesseract.image_to_string(adaptive)
        combined_text = f"{text_enhanced}\n{text_adaptive}".strip()

        return extract_aadhaar_fields(combined_text), None
    except Exception as exc:
        empty_fields = AadhaarFields(
            raw_text="",
            uids=[],
            primary_uid=None,
            verhoeff_valid=False,
            dob=None,
            gender=None,
            extracted_name=None,
            keyword_matched=False,
        )
        return empty_fields, str(exc)


def analyze_quality(img_rgb: np.ndarray) -> QualityReport:
    """Analyze image edge density, sharpness (Laplacian variance), and brightness."""
    resized = cv2.resize(img_rgb, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.count_nonzero(edges)) / (256 * 256)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))

    low_quality = edge_density < 0.012 or sharpness < 25.0 or brightness < 35.0 or brightness > 235.0
    status = "LOW_QUALITY" if low_quality else "GOOD"
    return QualityReport(
        status=status,
        edge_density=round(edge_density * 100.0, 2),
        sharpness=round(sharpness, 2),
        brightness=round(brightness, 1),
    )


def names_match(entered_name: str, ocr_text: str) -> bool:
    """Check whether significant tokens of the user-entered name appear in OCR text."""
    tokens = [tok.lower() for tok in entered_name.split() if len(tok) >= 2]
    if not tokens:
        return False
    lowered_text = ocr_text.lower()
    matched = sum(1 for tok in tokens if tok in lowered_text)
    return matched >= max(1, len(tokens) // 2)


def classify_document(
    face_ok: bool,
    qr_ok: bool,
    logo_ok: bool,
    fields: AadhaarFields,
    quality: QualityReport,
    ocr_error: Optional[str],
    name_matched: bool,
) -> Tuple[str, str]:
    """Classify document into Genuine Aadhaar, Fake Aadhaar, Possible Aadhaar, or Not an Aadhaar."""
    has_uid = fields.primary_uid is not None
    has_aadhaar_context = fields.keyword_matched or logo_ok or qr_ok

    if ocr_error:
        if face_ok and (logo_ok or qr_ok):
            return "Possible Aadhaar", "OCR engine unavailable; visual Aadhaar indicators detected."
        return "Not an Aadhaar", "OCR engine unavailable and insufficient Aadhaar visual markers found."

    if not has_uid and not fields.keyword_matched:
        if face_ok and (logo_ok or qr_ok):
            return "Possible Aadhaar", "Looks like an Aadhaar card, but 12-digit UID could not be read clearly."
        return "Not an Aadhaar", "Missing Aadhaar UID, keywords, and standard card markers."

    if fields.keyword_matched and not has_uid:
        return "Fake Aadhaar", "Aadhaar text detected, but valid 12-digit UID number is missing or tampered."

    if not face_ok:
        return "Fake Aadhaar", "Valid portrait face could not be detected on the document."

    if quality.status == "LOW_QUALITY":
        return "Possible Aadhaar", "Aadhaar indicators found, but image quality/sharpness is too low for full verification."

    if not name_matched and fields.raw_text:
        return "Possible Aadhaar", "Document structure valid, but entered name did not clearly match OCR text."

    return "Genuine Aadhaar", "All structural, visual, quality, and OCR checks passed."


def generate_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize verification history DataFrame as UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def generate_pdf_bytes(df: pd.DataFrame) -> BytesIO:
    """Generate a formatted PDF verification report using ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(letter), topMargin=30, bottomMargin=30)
    styles = getSampleStyleSheet()

    elements = [
        Paragraph("AI-Powered Fraud Management System for UID (Aadhaar)", styles["Title"]),
        Paragraph(
            f"Verification Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            styles["Normal"],
        ),
        Spacer(1, 16),
    ]

    table_data = [df.columns.tolist()] + df.astype(str).values.tolist()
    table = Table(table_data, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e78")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(table)
    doc.build(elements)
    buffer.seek(0)
    return buffer


def init_session_state() -> None:
    if "history" not in st.session_state:
        st.session_state.history: List[Dict[str, object]] = []
    if "logged_keys" not in st.session_state:
        st.session_state.logged_keys = set()


def render_verify_page() -> None:
    st.title("🪪 AI-Powered Aadhaar Fraud Management System")
    st.caption(
        "Intelligent document verification using OpenCV Haar Cascades, QR detection, "
        "logo verification, Tesseract OCR, and image quality analysis."
    )

    input_mode = st.radio("Select Input Method", ["Upload Image", "Use Camera"], horizontal=True)
    uploaded_file = (
        st.file_uploader("Upload Aadhaar Card Image", type=["jpg", "jpeg", "png"])
        if input_mode == "Upload Image"
        else st.camera_input("Capture Aadhaar Card Image")
    )

    user_name = st.text_input("Cardholder Name (as per Aadhaar)", placeholder="e.g. Rajesh Kumar")

    if not uploaded_file:
        st.info("Upload an Aadhaar image or capture one with your camera to begin verification.")
        return

    image_bytes = uploaded_file.getvalue()
    pil_image = Image.open(BytesIO(image_bytes)).convert("RGB")
    img_rgb = np.array(pil_image)

    if not user_name.strip():
        st.image(pil_image, caption="Uploaded Document Preview", width=420)
        st.warning("Please enter the cardholder name above to run verification.")
        return

    verify_clicked = st.button("Run Verification", type="primary")
    if not verify_clicked:
        st.image(pil_image, caption="Ready for Verification", width=420)
        return

    with st.spinner("Running computer vision and OCR checks..."):
        face_img, face_ok, face_count = detect_face(img_rgb)
        annotated_img, qr_ok, qr_data = detect_qr(face_img)
        logo_ok = detect_logo(img_rgb)
        quality = analyze_quality(img_rgb)
        fields, ocr_error = run_ocr_verification(img_rgb)
        name_matched = names_match(user_name, fields.raw_text) if fields.raw_text else False

        classification, reason = classify_document(
            face_ok=face_ok,
            qr_ok=qr_ok,
            logo_ok=logo_ok,
            fields=fields,
            quality=quality,
            ocr_error=ocr_error,
            name_matched=name_matched,
        )

    col_orig, col_det = st.columns(2)
    with col_orig:
        st.image(pil_image, caption="Original Image", use_container_width=True)
    with col_det:
        st.image(annotated_img, caption="Detected Features (Face & QR)", use_container_width=True)

    st.subheader("Classification Result")
    if classification == "Genuine Aadhaar":
        st.success(f"**{classification}** — {reason}")
    elif classification == "Possible Aadhaar":
        st.warning(f"**{classification}** — {reason}")
    else:
        st.error(f"**{classification}** — {reason}")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Face Detection", f"Passed ({face_count})" if face_ok else "Missing")
    m2.metric("QR Code", "Detected" if qr_ok else "Not Found")
    m3.metric("Logo Check", "Verified" if logo_ok else "Not Found")
    m4.metric("Quality", quality.status)
    m5.metric("UID Detected", mask_uid(fields.primary_uid))

    with st.expander("Detailed Validation & OCR Breakdown", expanded=True):
        details_col1, details_col2 = st.columns(2)
        with details_col1:
            st.write("**Extracted Aadhaar Details**")
            st.write(f"- **UID (Formatted):** `{format_uid(fields.primary_uid) if fields.primary_uid else 'Not detected'}`")
            st.write(f"- **Verhoeff Checksum:** {'Valid' if fields.verhoeff_valid else 'Unverified / Sample'}")
            st.write(f"- **Extracted Name:** {fields.extracted_name or 'Not detected'}")
            st.write(f"- **Entered Name Match:** {'Matched' if name_matched else 'Not matched'}")
            st.write(f"- **DOB / YOB:** {fields.dob or 'Not detected'}")
            st.write(f"- **Gender:** {fields.gender or 'Not detected'}")
            st.write(f"- **Official Keywords:** {'Found' if fields.keyword_matched else 'Not found'}")

        with details_col2:
            st.write("**Document Quality & QR Metrics**")
            st.write(f"- **Sharpness (Laplacian Var):** {quality.sharpness}")
            st.write(f"- **Edge Density:** {quality.edge_density}%")
            st.write(f"- **Mean Brightness:** {quality.brightness}")
            st.write(f"- **QR Payload Available:** {'Yes' if qr_data else 'No'}")
            if ocr_error:
                st.warning(f"Tesseract OCR note: {ocr_error}")

        if fields.raw_text:
            st.text_area("Raw OCR Output", value=fields.raw_text, height=120, disabled=True)

    digest = hashlib.sha256(image_bytes).hexdigest()[:12]
    dedup_key = f"{digest}:{user_name.strip().lower()}"
    if dedup_key not in st.session_state.logged_keys:
        st.session_state.logged_keys.add(dedup_key)
        st.session_state.history.append(
            {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Name": user_name.strip(),
                "Masked UID": mask_uid(fields.primary_uid),
                "Face": "Yes" if face_ok else "No",
                "QR": "Yes" if qr_ok else "No",
                "Logo": "Yes" if logo_ok else "No",
                "Quality": quality.status,
                "Result": classification,
            }
        )


def render_history_page() -> None:
    st.title("📜 Verification History & Reports")

    if not st.session_state.history:
        st.info("No verifications recorded in this session yet.")
        return

    df = pd.DataFrame(st.session_state.history)
    st.dataframe(df, use_container_width=True)

    dl_col1, dl_col2, clear_col = st.columns([1, 1, 1])
    with dl_col1:
        st.download_button(
            "⬇️ Download CSV Report",
            data=generate_csv_bytes(df),
            file_name="aadhaar_verification_history.csv",
            mime="text/csv",
        )
    with dl_col2:
        try:
            pdf_buffer = generate_pdf_bytes(df)
            st.download_button(
                "⬇️ Download PDF Report",
                data=pdf_buffer,
                file_name="aadhaar_verification_history.pdf",
                mime="application/pdf",
            )
        except ImportError:
            st.warning("Install `reportlab` to enable PDF report downloads.")
    with clear_col:
        if st.button("Clear History"):
            st.session_state.history = []
            st.session_state.logged_keys = set()
            st.rerun()


def main() -> None:
    init_session_state()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Verify Document", "Verification History"])

    st.sidebar.markdown("---")
    st.sidebar.subheader("Environment Status")
    st.sidebar.write(f"Tesseract OCR: {'Ready' if TESSERACT_PATH else 'Not detected on PATH'}")
    st.sidebar.write(f"Recorded Checks: {len(st.session_state.history)}")

    if page == "Verify Document":
        render_verify_page()
    else:
        render_history_page()


if __name__ == "__main__":
    main()
