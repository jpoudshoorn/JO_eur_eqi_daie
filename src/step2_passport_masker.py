from dataclasses import dataclass
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
import io
import logging
import os
from pathlib import Path
import re
from typing import Any

import cv2
import extract_msg
import numpy as np
import pymupdf
from PIL import Image, ImageOps
from rapidocr_onnxruntime import RapidOCR

log = logging.getLogger(__name__)

_OCR_ENGINE: RapidOCR | None = None
_FACE_CASCADE: cv2.CascadeClassifier | None = None


def get_ocr_engine() -> RapidOCR:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def get_face_cascade() -> cv2.CascadeClassifier:
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        _FACE_CASCADE = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _FACE_CASCADE


def mask_file(input_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Process a single file (.eml, .msg, .pdf, or image) and write out the result."""
    src_path = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / src_path.name

    ext = src_path.suffix.lower()
    if ext == ".eml":
        assessment = process_eml_file(str(src_path), str(out_path))
    elif ext == ".msg":
        out_path = out_path.with_suffix(".eml")
        assessment = process_msg_file(str(src_path), str(out_path))
    elif ext == ".pdf":
        raw_bytes = src_path.read_bytes()
        masked_bytes, assessment = mask_pdf_bytes(raw_bytes)
        out_path.write_bytes(masked_bytes)
    else:
        raw_bytes = src_path.read_bytes()
        masked_bytes, assessment = mask_image_bytes(raw_bytes)
        out_path.write_bytes(masked_bytes)

    return {
        "input_path": str(src_path),
        "output_path": str(out_path),
        "redacted": assessment.redacted,
        "score": assessment.score,
        "scores": list(assessment.scores),
        "requires_manual_review": assessment.requires_manual_review,
    }


# 0. TUNABLE CONSTANTS & SCORING CONFIG


OCR_MAX_DIM = 2200          # longest side (px) fed to the OCR
MIN_OCR_CONF = 0.65         # ignore OCR lines below this confidence
MIN_LINE_FRACTION = 0.12    # an MRZ line must be >= 12% of the shortest page side
PAIR_MAX_LINES = 4.5        # line 2 must lie within 4.5 text-heights below line 1
PAIR_MAX_OFFSET = 0.45      # ...and be horizontally centred within 45% of the MRZ width

# Score thresholds and weights for passport identification
SCORE_THRESHOLD = 50        # minimum score required to trigger passport masking
SCORE_MANUAL_REVIEW_MIN = 25
SCORE_MRZ_FOUND = 50        # points awarded if MRZ is detected
SCORE_FACE_FOUND = 25       # points awarded if a passport photo/face is detected
SCORE_DOCNUM_FOUND = 25     # points awarded if a valid document number pattern matches
SCORE_BSN_VALID = 10        # points awarded if a valid BSN (11-test passed) is found
SCORE_KEYWORD_FOUND = 10    # points awarded for identity keywords (e.g. Passport, Kingdom)


@dataclass(frozen=True)
class MaskingResult:
    redacted: bool
    scores: tuple[int, ...] = ()

    @property
    def score(self) -> int:
        return max(self.scores, default=0)

    @property
    def requires_manual_review(self) -> bool:
        return any(SCORE_MANUAL_REVIEW_MIN <= score < SCORE_THRESHOLD for score in self.scores)


def combine_masking_results(results: list[MaskingResult]) -> MaskingResult:
    return MaskingResult(
        redacted=any(result.redacted for result in results),
        scores=tuple(score for result in results for score in result.scores),
    )


# Geometry of an ICAO TD3 passport data page, relative to the MRZ width.
CARD_PAD_X = 0.07
CARD_PAD_BOTTOM = 0.10
CARD_HEIGHT = 0.90
OCR_FRAMES = (0, 1, 2, 3)


# 1. PREPROCESSING & FEATURE DETECTION


def load_uniform_image(image_bytes: bytes) -> tuple[np.ndarray, str]:
    """Loads image bytes, fixes EXIF camera rotation, returns BGR numpy array and original format."""
    pil_img = Image.open(io.BytesIO(image_bytes))
    img_format = pil_img.format or "JPEG"
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR), img_format


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preprocess_for_ocr(img_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Resizes to at most OCR_MAX_DIM and normalizes contrast. Returns (gray, scale)."""
    h, w = img_bgr.shape[:2]
    scale = min(1.0, OCR_MAX_DIM / max(h, w))
    if scale < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return _CLAHE.apply(gray), scale


# 2. BSN, DOCUMENT NUMBER & KEYWORD DETECTION


def validate_elfproef(bsn_str: str) -> bool:
    """Checks whether a 9-digit string passes the Dutch BSN 11-test checksum."""
    if not re.fullmatch(r'\d{9}', bsn_str):
        return False
    digits = [int(d) for d in bsn_str]
    total = sum(d * w for d, w in zip(digits[:-1], range(9, 1, -1)))
    total -= digits[-1] * 1
    return total % 11 == 0


def find_valid_bsn(text: str) -> bool:
    """Scans text for 9-digit numbers matching the BSN elfproef."""
    potential_bsns = re.findall(r'\b\d{9}\b', text)
    return any(validate_elfproef(b) for b in potential_bsns)


def find_document_number(text: str) -> bool:
    """Scans text for common passport/ID document number patterns (e.g. 2 letters + 7 digits)."""
    # Dutch passport / ID card pattern follows this pattern
    # 2 Letters, 6 Alphanumeric, 1 Digit (total 9 characters) and the letter O is not used.
    pattern = r'\b[A-NP-Za-np-z]{2}[A-NP-Za-np-z0-9]{6}[0-9]\b'

    if re.search(pattern, text.upper()):
        return True
    return False


def find_keywords(text: str) -> bool:
    """Checks for identity-related keywords in Dutch, English, or French."""
    keywords = ["PASSPORT", "PASPOORT", "PASSEPORT", "BURGERSERVICENUMMER", "BSN", "REPUBLIC", "KINGDOM", "NEDERLAND"]
    upper_text = text.upper()
    return any(kw in upper_text for kw in keywords)


# 3. FACE / PASSPORT PHOTO DETECTION


def detect_face(img_bgr: np.ndarray) -> bool:
    """Detects whether a face (passport photo) is present using OpenCV Haar Cascades."""
    try:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        return len(faces) > 0
    except Exception as e:
        log.debug("Face detection skipped or failed: %s", e)
        return False


# 4. MRZ DETECTION & SCORING ENGINE


def is_valid_upright_mrz_line1(clean_text: str) -> bool:
    if re.search(r"^[PIACV][<KL0O][A-Z]{2,3}", clean_text):
        return True
    letters = sum(c.isalpha() for c in clean_text)
    digits = sum(c.isdigit() for c in clean_text)
    return "<<" in clean_text and letters >= 8 and digits <= 2


def is_valid_mrz_line2(clean_text: str) -> bool:
    digits = sum(c.isdigit() for c in clean_text)
    return len(clean_text) >= 18 and digits >= 6 and "<" in clean_text.replace("K", "<")


@dataclass(frozen=True)
class TextLine:
    pts: np.ndarray
    u: np.ndarray
    v: np.ndarray
    length: float
    height: float
    center: np.ndarray


def make_text_line(box_points) -> TextLine | None:
    tl, tr, br, bl = np.asarray(box_points, dtype=np.float32)
    top_to_right = ((tr - tl) + (br - bl)) / 2.0
    length = float(np.linalg.norm(top_to_right))
    if length == 0 or abs(top_to_right[0]) < abs(top_to_right[1]):
        return None
    u = top_to_right / length
    v = np.array([-u[1], u[0]], dtype=np.float32)
    height = float((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0)
    return TextLine(np.asarray([tl, tr, br, bl], np.float32), u, v, length, height, np.mean([tl, tr, br, bl], axis=0))


def frame_to_original(pts: np.ndarray, k: int, w: int, h: int) -> np.ndarray:
    x, y = pts[..., 0], pts[..., 1]
    if k == 0:
        return pts
    if k == 1:
        return np.stack([w - y, x], axis=-1)
    if k == 2:
        return np.stack([w - x, h - y], axis=-1)
    return np.stack([y, h - x], axis=-1)


def passport_polygon(anchor: TextLine, line2_candidates: list[TextLine]) -> np.ndarray:
    u, v = anchor.u, anchor.v
    mrz = [anchor]
    for l2 in line2_candidates:
        d = l2.center - anchor.center
        if 0 < d @ v < anchor.height * PAIR_MAX_LINES and abs(d @ u) < anchor.length * PAIR_MAX_OFFSET:
            mrz.append(l2)

    stacked = np.vstack([line.pts for line in mrz])
    u_min, u_max = (stacked @ u).min(), (stacked @ u).max()
    v_max = (stacked @ v).max()
    if len(mrz) == 1:
        v_max += anchor.height * 1.8

    width = u_max - u_min
    u1, u2 = u_min - CARD_PAD_X * width, u_max + CARD_PAD_X * width
    v2 = v_max + CARD_PAD_BOTTOM * width
    v1 = v2 - CARD_HEIGHT * width
    return np.array([u1 * u + v1 * v, u2 * u + v1 * v, u2 * u + v2 * v, u1 * u + v2 * v], dtype=np.float32)


def find_passport_polygons(
    img_bgr: np.ndarray, gray: np.ndarray
) -> tuple[list[np.ndarray], int]:
    h, w = gray.shape[:2]
    min_len = min(h, w) * MIN_LINE_FRACTION
    polygons: list[np.ndarray] = []

    # Accumulate all OCR recognized text across frames for heuristic checks
    full_ocr_text = ""

    for k in OCR_FRAMES:
        frame = np.ascontiguousarray(np.rot90(gray, k))
        result, _ = get_ocr_engine()(frame, use_det=True, use_cls=False, use_rec=True)
        if not result:
            continue

        line1, line2 = [], []
        for box_points, text, conf in result:
            clean = text.strip().upper().replace(" ", "")
            full_ocr_text += " " + clean
            if float(conf) < MIN_OCR_CONF or len(clean) < 10:
                continue
            line = make_text_line(box_points)
            if line is None or line.length < min_len:
                continue
            if is_valid_upright_mrz_line1(clean):
                line1.append(line)
            elif is_valid_mrz_line2(clean):
                line2.append(line)

        for anchor in line1:
            poly = passport_polygon(anchor, line2)
            polygons.append(frame_to_original(poly, k, w, h))

    # --- SCORING SYSTEM CHECK ---
    # If no MRZ lines were explicitly found, evaluate secondary signals to score the document
    if polygons:
        score = SCORE_MRZ_FOUND
    else:
        score = 0
        if find_valid_bsn(full_ocr_text):
            score += SCORE_BSN_VALID
        if find_document_number(full_ocr_text):
            score += SCORE_DOCNUM_FOUND
        if find_keywords(full_ocr_text):
            score += SCORE_KEYWORD_FOUND
        if detect_face(img_bgr):
            score += SCORE_FACE_FOUND

        log.info("Evaluated document confidence score: %d (Threshold: %d)", score, SCORE_THRESHOLD)
        
        # If score exceeds threshold, fallback to masking the entire image or central document region
        if score >= SCORE_THRESHOLD:
            log.info("Document passed scoring threshold via heuristic signals. Masking entire image.")
            full_page_poly = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
            polygons.append(full_page_poly)

    return deduplicate_polygons(polygons), score


def deduplicate_polygons(polygons: list[np.ndarray]) -> list[np.ndarray]:
    kept: list[np.ndarray] = []
    for poly in sorted(polygons, key=cv2.contourArea, reverse=True):
        cx, cy = poly.mean(axis=0)
        if not any(cv2.pointPolygonTest(k.reshape(-1, 1, 2), (float(cx), float(cy)), False) >= 0 for k in kept):
            kept.append(poly)
    return kept


def mask_all_passports_in_array(img_bgr: np.ndarray) -> tuple[np.ndarray, int, int]:
    gray, scale = preprocess_for_ocr(img_bgr)
    polygons, score = find_passport_polygons(img_bgr, gray)
    for poly in polygons:
        cv2.fillPoly(img_bgr, [np.round(poly / scale).astype(np.int32)], (0, 0, 0))
        log.info("Passport masked at %s", np.round(poly / scale).astype(int).tolist())
    return img_bgr, len(polygons), score


# 5. IN-MEMORY MASKING (IMAGE & PDF)

def encode_image(img_bgr: np.ndarray, as_jpeg: bool, jpeg_quality: int = 85) -> bytes | None:
    if as_jpeg:
        ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    else:
        ok, buf = cv2.imencode(".png", img_bgr)
    return buf.tobytes() if ok else None


def mask_image_bytes(
    image_bytes: bytes, force_jpeg: bool = False, jpeg_quality: int = 85
) -> tuple[bytes, MaskingResult]:
    try:
        img_bgr, img_format = load_uniform_image(image_bytes)
    except Exception as e:
        log.warning("Could not decode image bytes: %s", e)
        return image_bytes, MaskingResult(redacted=False)

    img_bgr, count, score = mask_all_passports_in_array(img_bgr)
    assessment = MaskingResult(redacted=count > 0, scores=(score,))
    if count == 0:
        return image_bytes, assessment

    encoded = encode_image(img_bgr, force_jpeg or img_format.upper() in ("JPEG", "JPG"), jpeg_quality)
    return (encoded, assessment) if encoded else (image_bytes, MaskingResult(False, (score,)))


def render_page(page: "pymupdf.Page", dpi: int = 200) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def mask_pdf_bytes(pdf_bytes: bytes) -> tuple[bytes, MaskingResult]:
    try:
        src_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as e:
        log.warning("Could not open PDF bytes: %s", e)
        return pdf_bytes, MaskingResult(redacted=False)

    out_doc = pymupdf.open()
    any_redacted = False
    page_results: list[MaskingResult] = []
    try:
        for page_num, page in enumerate(src_doc):
            img_bgr, count, score = mask_all_passports_in_array(render_page(page))
            encoded = encode_image(img_bgr, as_jpeg=True) if count else None

            if encoded:
                any_redacted = True
                page_results.append(MaskingResult(redacted=True, scores=(score,)))
                log.info("%d passport(s) masked on PDF page %d", count, page_num + 1)
                new_page = out_doc.new_page(width=page.rect.width, height=page.rect.height)
                new_page.insert_image(page.rect, stream=encoded)
            else:
                page_results.append(MaskingResult(redacted=False, scores=(score,)))
                out_doc.insert_pdf(src_doc, from_page=page_num, to_page=page_num)

        assessment = combine_masking_results(page_results)
        if not any_redacted:
            return pdf_bytes, assessment

        buffer = io.BytesIO()
        out_doc.save(buffer, garbage=4, deflate=True)
        return buffer.getvalue(), assessment
    finally:
        out_doc.close()
        src_doc.close()


# 6. EMAIL PROCESSING


def mask_email_attachments(msg: EmailMessage, input_email_path: str) -> MaskingResult:
    attachment_results: list[MaskingResult] = []

    for part in msg.walk():
        if part.is_multipart():
            continue

        content_type = part.get_content_type().lower()
        filename = part.get_filename() or ""
        content_disposition = part.get_content_disposition()
        content_id = part.get("Content-ID")

        if content_type.startswith("image/") or filename.lower().endswith((".jpg", ".jpeg", ".png")):
            raw_bytes = part.get_payload(decode=True)
            if raw_bytes:
                masked_bytes, assessment = mask_image_bytes(raw_bytes)
                attachment_results.append(assessment)
                if assessment.redacted:
                    subtype = "jpeg" if masked_bytes[:3] == b"\xff\xd8\xff" else "png"
                    part.set_content(
                        masked_bytes,
                        maintype="image",
                        subtype=subtype,
                        disposition=content_disposition,
                        filename=filename if filename else None,
                    )
                    if content_id:
                        part["Content-ID"] = content_id
                    log.info("Masked image part %r in %s", filename or content_id, input_email_path)

        elif content_type == "application/pdf" or filename.lower().endswith(".pdf"):
            raw_bytes = part.get_payload(decode=True)
            if raw_bytes:
                masked_pdf_bytes, assessment = mask_pdf_bytes(raw_bytes)
                attachment_results.append(assessment)
                if assessment.redacted:
                    part.set_content(
                        masked_pdf_bytes,
                        maintype="application",
                        subtype="pdf",
                        disposition=content_disposition or "attachment",
                        filename=filename if filename else "document.pdf",
                    )
                    if content_id:
                        part["Content-ID"] = content_id
                    log.info("Masked PDF attachment %r in %s", filename, input_email_path)

    return combine_masking_results(attachment_results)


def process_eml_file(input_eml_path: str, output_eml_path: str) -> MaskingResult:
    with open(input_eml_path, "rb") as f:
        msg = BytesParser(policy=policy.default).parse(f)

    assessment = mask_email_attachments(msg, input_eml_path)
    with open(output_eml_path, "wb") as f:
        f.write(msg.as_bytes())

    return assessment


def process_msg_file(input_msg_path: str, output_eml_path: str) -> MaskingResult:
    msg = extract_msg.openMsg(input_msg_path)
    try:
        email_message = msg.asEmailMessage()
    finally:
        msg.close()

    assessment = mask_email_attachments(email_message, input_msg_path)
    with open(output_eml_path, "wb") as f:
        f.write(email_message.as_bytes())

    return assessment


# 7. UNIVERSAL CLI / TEST RUNNER


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    input_file = "test1.eml"
    output_file = "masked_mail.eml"

    if not os.path.exists(input_file):
        log.error("Place %r in this folder to test.", input_file)
    else:
        ext = os.path.splitext(input_file)[1].lower()
        
        if ext == ".eml":
            assessment = process_eml_file(input_file, output_file)
            print(f"[DONE] EML processed. Redacted: {assessment.redacted} -> {output_file}")
            
        elif ext == ".pdf":
            with open(input_file, "rb") as f:
                masked_bytes, assessment = mask_pdf_bytes(f.read())
            with open(output_file, "wol" if False else "wb") as f:
                f.write(masked_bytes)
            print(f"[DONE] PDF processed. Redacted: {assessment.redacted} -> {output_file}")
            
        else:
            with open(input_file, "rb") as f:
                masked_bytes, assessment = mask_image_bytes(f.read())
            with open(output_file, "wb") as f:
                f.write(masked_bytes)
            print(f"[DONE] Image processed. Redacted: {assessment.redacted} -> {output_file}")