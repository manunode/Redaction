#!/usr/bin/env python3
"""
Indian Institutional Document PII Anonymizer
=============================================

Automatically detects and blurs sensitive personal information in
screenshots of Indian institutional systems (IITs, NITs, universities, etc.).

Pipeline:
  1. OCR (EasyOCR) → text regions with bounding boxes
  2. Classify each region: field-label (keep) vs sensitive (blur)
     - Regex patterns for Indian IDs (roll numbers, Aadhaar, PAN, phone, email)
     - NER via spaCy for person/org names (optional, improves accuracy)
     - Heuristic name detection (ALL-CAPS multi-word, prefix patterns)
     - Fuzzy field-label matching to protect UI text
     - Devanagari text detection (likely personal in English-UI systems)
  3. Spatial context: values adjacent to sensitive labels get blurred
  4. Gaussian blur applied to all sensitive bounding boxes

Usage:
    python blur_pii.py input.jpg output.jpg
    python blur_pii.py input.png output.png --verbose
    python blur_pii.py --dir ./screenshots --output-dir ./blurred
"""

import cv2
import numpy as np
import easyocr
import re
import sys
import argparse
from pathlib import Path

# ── Optional dependencies ────────────────────────────────────────
try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    HAS_SPACY = True
except Exception:
    HAS_SPACY = False

# ═════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═════════════════════════════════════════════════════════════════

# UI / field labels that should NEVER be blurred (lowercase).
FIELD_LABELS: set[str] = {
    # Table headers & form labels
    "student id", "name", "grade", "remarks", "status",
    "exam type", "roll number", "roll no", "department",
    "degree", "mobile", "phone", "email", "email id",
    "applied date", "approval status", "amount",
    "user id", "user name", "username", "action",
    "date time", "datetime", "date",
    # Page titles & section headers
    "grade entry", "thread of grades changed",
    "student no dues", "student remarks", "info",
    "general", "record is readonly",
    # Status values & legends
    "pending", "saved", "course audited",
    "cleared", "not cleared", "not applicable",
    "reg", "actions", "status report",
    # Grade codes
    "aa", "ab", "bb", "bc", "cc", "cd", "dd", "ff", "fp",
    "sa", "pp", "np", "as", "ii", "ss", "xx",
    # Navigation & UI chrome
    "search", "page", "recs", "unit", "layouts",
    "course", "sem", "semester", "hindi",
    "click add new", "powered by",
    # Common form labels
    "father name", "mother name", "guardian name",
    "address", "city", "state", "pin", "pincode",
    "category", "gender", "dob", "date of birth",
    "blood group", "nationality", "religion",
    "admission year", "batch", "section", "hostel",
    "room", "program", "branch", "specialization",
    "cgpa", "sgpa", "credits",
    # Degree / qualification abbreviations (OCR may add spaces: "M. Tech")
    "b.tech", "m.tech", "btech", "mtech", "b. tech", "m. tech",
    "b.e", "m.e", "b.e.", "m.e.", "b. e", "m. e",
    "b.sc", "m.sc", "b. sc", "m. sc", "bsc", "msc",
    "b.a", "m.a", "b. a", "m. a", "ba", "ma",
    "b.com", "m.com", "b. com", "m. com", "bcom", "mcom",
    "b.arch", "m.arch", "b. arch", "m. arch",
    "b.des", "m.des", "b. des", "m. des",
    "b.pharm", "m.pharm", "b. pharm", "m. pharm",
    "b.ed", "m.ed", "b. ed", "m. ed",
    "ph.d", "ph. d", "phd", "m.phil", "m. phil", "mphil",
    "mba", "mca", "bca", "bba", "llb", "ll.b", "llm", "ll.m",
    "diploma", "dual degree", "integrated",
    "ms", "m.s", "m. s", "m.s.",
    # Misc
    "updated", "inserted", "deleted",
    "number of students registered",
    "number of grades assigned",
    "number of grades not assigned",
    "date grades locked", "view remarks",
    # Common button labels
    "submit", "save", "cancel", "delete", "edit", "view",
    "update", "add", "remove", "back", "next", "previous",
    "print", "download", "upload", "close", "ok", "yes", "no",
    "apply", "approve", "reject", "forward", "verify",
    "no dues form", "no dues", "dues",
}

# Labels whose adjacent *values* are personal data.
SENSITIVE_VALUE_LABELS: set[str] = {
    "name", "user name", "username", "student name",
    "user id", "userid", "student id",
    "roll number", "roll no", "enrollment",
    "mobile", "phone", "email", "email id",
    "father name", "mother name", "guardian name",
    "address", "aadhaar", "pan", "contact",
    "applicant name", "employee name", "employee id",
}

# Words that indicate the text is NOT a person name.
NON_NAME_KEYWORDS: set[str] = {
    # Department / discipline words
    "engineering", "science", "technology", "department", "physics",
    "chemistry", "mathematics", "humanities", "management", "design",
    "architecture", "applicable", "report", "status", "medical",
    "institute", "university", "college", "school", "academy",
    "computing", "biological", "environmental", "biotechnology",
    "metallurgy", "mining", "textile", "petroleum", "ceramic",
    "biosciences", "electronics", "electrical", "mechanical",
    "civil", "chemical", "materials", "aerospace", "industrial",
    "computer", "information", "communication",
    # Course / subject words
    "devices", "circuits", "systems", "networks", "structures",
    "processes", "machines", "theory", "analysis", "programming",
    "algorithms", "signals", "control", "power", "digital",
    "analog", "microprocessor", "database", "operating", "compiler",
    "solid", "state", "quantum", "thermodynamics", "fluid",
    "mechanics", "dynamics", "statics", "kinematics", "robotics",
    "laboratory", "lab", "workshop", "seminar", "project",
    "software", "hardware", "data", "machine", "learning",
    "artificial", "intelligence", "deep", "neural",
    # Degree-related words (prevent "M. Tech" → name false positive)
    "tech", "engg", "sc", "com", "pharm", "phil", "ed",
    # Other non-name multi-word phrases
    "entry", "report", "form", "list", "record", "table",
    "details", "summary", "overview", "dashboard",
}

# ── Regex patterns for sensitive Indian data ─────────────────────
SENSITIVE_PATTERNS: dict[str, re.Pattern] = {
    "roll_number": re.compile(
        r"\b\d{4}[A-Za-z]{2,5}\d{3,5}\b"          # 2019UEE0108
    ),
    "indian_phone": re.compile(
        r"\b(?:\+91[\s-]?)?[6-9]\d{9}\b"
    ),
    "email": re.compile(
        r"\b[\w.-]+@[\w.-]+\.\w{2,}\b", re.IGNORECASE
    ),
    "aadhaar": re.compile(
        r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"
    ),
    "pan_card": re.compile(
        r"\b[A-Z]{5}\d{4}[A-Z]\b"
    ),
    "titled_name": re.compile(
        r"\b(?:Mr|Mrs|Ms|Dr|Prof|Shri|Smt|Sri|Kumari)"
        r"\b\.?\s*[A-Z]", re.IGNORECASE
    ),
    "alphanumeric_id": re.compile(
        r"\b[A-Za-z]{1,5}[A-Z]{1,5}\d{4,8}\b"      # lITJMU11044
    ),
}

INSTITUTION_PATTERN = re.compile(
    r"(?:indian\s+institute|iit[\s\b]|nit[\s\b]|iiit[\s\b]|iiser|bits|"
    r"institute\s+of\s+technology|national\s+institute|"
    r"(?:central|state)\s+university|"
    r"college\s+of\s+engineering|"
    r"(?:deemed|private)\s+university)",
    re.IGNORECASE,
)

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Degree / qualification patterns (catches OCR variations like "M .Tech", "B. Tech")
DEGREE_RE = re.compile(
    r"^(?:B|M|Ph)\s*\.?\s*(?:Tech|Sc|A|Com|Arch|Des|Pharm|Ed|Phil|E|S)\b\.?$"
    r"|^(?:MBA|MCA|BCA|BBA|LLB|LLM|PHD|Diploma|Integrated)\b",
    re.IGNORECASE,
)

# Hindi UI labels that should NOT be blurred.
HINDI_UI_LABELS: set[str] = {
    "\u0939\u093F\u0902\u0926\u0940",      # हिंदी
    "\u0939\u093F\u0928\u094D\u0926\u0940", # हिन्दी
    "\u0916\u094B\u091C",                    # खोज
    "\u092A\u0943\u0937\u094D\u0920",        # पृष्ठ
}


# ═════════════════════════════════════════════════════════════════
# DETECTION HELPERS
# ═════════════════════════════════════════════════════════════════

def _normalize(text: str) -> str:
    """Lowercase, strip whitespace / trailing punctuation."""
    return text.strip().rstrip(":").rstrip(".").lower().strip()


def is_field_label(text: str) -> bool:
    """Return True if *text* is a known UI label that must stay visible."""
    norm = _normalize(text)
    if norm in FIELD_LABELS:
        return True

    # Fuzzy prefix/suffix match (handles minor OCR artefacts).
    for label in FIELD_LABELS:
        if len(norm) > 3 and len(label) > 3:
            if norm.startswith(label) or label.startswith(norm):
                shorter = min(len(norm), len(label))
                longer = max(len(norm), len(label))
                if shorter / longer > 0.75:
                    return True

    # Pattern-based label detection
    if re.match(r"^(number\s+of|total\s+|date\s+|indicates\s+)", norm):
        return True

    # Very short non-digit tokens (like "#", "S", etc.)
    if len(norm) <= 2 and not norm.isdigit():
        return True

    return False


def _contains_devanagari(text: str) -> bool:
    return bool(DEVANAGARI_RE.search(text))


def _is_hindi_ui_label(text: str) -> bool:
    return text.strip() in HINDI_UI_LABELS


def _matches_sensitive_pattern(text: str) -> str | None:
    """Return pattern name if any regex matches, else None."""
    for name, pat in SENSITIVE_PATTERNS.items():
        if pat.search(text):
            return name
    return None


def _is_institution_name(text: str) -> bool:
    return bool(INSTITUTION_PATTERN.search(text))


def _is_likely_indian_name(text: str) -> bool:
    """
    Heuristic for Indian person names:
      - 2-5 words, each starting uppercase, all alphabetic (allowing dots/hyphens)
      - None of the words are known non-name keywords
      - Not a known field label
    """
    words = text.strip().split()
    if len(words) < 2 or len(words) > 5:
        return False
    for w in words:
        if w.lower() in NON_NAME_KEYWORDS:
            return False
    if is_field_label(text):
        return False
    for w in words:
        if len(w) < 1 or not w[0].isupper():
            return False
        if not re.match(r"^[A-Za-z.\-']+$", w):
            return False
    # At least one word >= 3 chars (avoids matching grade pairs like "BC CD")
    if not any(len(w) >= 3 for w in words):
        return False
    return True


def _is_prefixed_name(text: str) -> bool:
    """Detect MD.Imranuddin, Dr.Kumar, etc."""
    return bool(
        re.match(
            r"^(?:MD|Mr|Mrs|Ms|Dr|Prof|Shri|Smt|Sri|Km|Er)\b\.?\s*[A-Z][a-z]+",
            text.strip(),
        )
    )


# ═════════════════════════════════════════════════════════════════
# MAIN CLASSIFIER
# ═════════════════════════════════════════════════════════════════

def classify_text(text: str) -> tuple[bool, str]:
    """
    Decide whether a single OCR text region is sensitive.

    Returns
    -------
    (should_blur, reason)
    """
    cleaned = text.strip()
    if not cleaned or len(cleaned) < 2:
        return False, "too_short"

    # ── 1. Known field label → keep ──────────────────────────────
    if is_field_label(cleaned):
        return False, "field_label"

    # ── 2. Pure date / timestamp → keep ──────────────────────────
    if re.match(r"^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}$", cleaned):
        return False, "date"
    if re.match(
        r"^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\s+\d{2}:\d{2}(:\d{2})?$", cleaned
    ):
        return False, "timestamp"

    # ── 3. Short number (page number, serial, etc.) → keep ───────
    if re.match(r"^\d{1,4}$", cleaned):
        return False, "short_number"

    # ── 3b. Degree / qualification abbreviation → keep ───────────
    if DEGREE_RE.match(cleaned):
        return False, "degree"

    # ── 4. label:value pairs ─────────────────────────────────────
    if ":" in cleaned:
        label_part, _, value_part = cleaned.partition(":")
        label_norm = _normalize(label_part)
        value_part = value_part.strip()

        if label_norm in SENSITIVE_VALUE_LABELS and value_part:
            return True, f"value_of_{label_norm}"

        # If the label side is a known label, classify only the value.
        if is_field_label(label_part) and value_part:
            return classify_text(value_part)

    # ── 5. Institution name → blur ───────────────────────────────
    if _is_institution_name(cleaned):
        return True, "institution_name"

    # ── 6. Devanagari text (likely personal in English-UI) → blur
    if _contains_devanagari(cleaned) and not _is_hindi_ui_label(cleaned):
        return True, "devanagari_personal"

    # ── 7. Regex patterns (IDs, phone, email …) → blur ──────────
    pat = _matches_sensitive_pattern(cleaned)
    if pat:
        return True, f"pattern_{pat}"

    # ── 8. spaCy NER (if available) ──────────────────────────────
    if HAS_SPACY:
        doc = nlp(cleaned)
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                return True, "ner_person"
            if ent.label_ == "ORG" and _is_institution_name(ent.text):
                return True, "ner_org_institution"

    # ── 9. Heuristic: likely Indian name ─────────────────────────
    if _is_likely_indian_name(cleaned):
        return True, "likely_name"

    # ── 10. Prefixed name (MD.X, Dr.X, …) ───────────────────────
    if _is_prefixed_name(cleaned):
        return True, "prefixed_name"

    return False, "not_sensitive"


# ═════════════════════════════════════════════════════════════════
# SPATIAL CONTEXT (second pass)
# ═════════════════════════════════════════════════════════════════

def _bbox_rect(bbox):
    """Convert EasyOCR bbox → (x_min, y_min, x_max, y_max)."""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return min(xs), min(ys), max(xs), max(ys)


def _is_right_adjacent(label_bbox, value_bbox, gap_px=300):
    """True if *value_bbox* sits to the right of *label_bbox* on ≈ same line."""
    lx1, ly1, lx2, ly2 = _bbox_rect(label_bbox)
    vx1, vy1, vx2, vy2 = _bbox_rect(value_bbox)

    # Value must start after label ends.
    if vx1 < lx2:
        return False

    # Horizontal gap within threshold.
    if vx1 - lx2 > gap_px:
        return False

    # Vertical overlap ≥ 30 % of label height.
    label_h = ly2 - ly1
    if label_h <= 0:
        return False
    overlap = max(0, min(ly2, vy2) - max(ly1, vy1))
    return overlap / label_h >= 0.3


def _apply_spatial_context(
    detections: list,
    classifications: list[tuple[bool, str]],
    verbose: bool = False,
) -> list[tuple[bool, str]]:
    """
    Second pass: if a text region sits next to a sensitive label
    (like "Name", "User ID"), mark it as sensitive even if the first
    pass didn't flag it.
    """
    # Collect indices of sensitive-label detections.
    label_indices: list[int] = []
    for i, (_bbox, text, _conf) in enumerate(detections):
        raw = text.split(":")[0] if ":" in text else text
        if _normalize(raw) in SENSITIVE_VALUE_LABELS:
            label_indices.append(i)

    out = list(classifications)
    for li in label_indices:
        label_bbox = detections[li][0]
        label_text = detections[li][1]
        for vi, (v_bbox, v_text, _) in enumerate(detections):
            if vi == li:
                continue
            if out[vi][0]:                       # already marked sensitive
                continue
            if is_field_label(v_text):
                continue
            if _is_right_adjacent(label_bbox, v_bbox):
                reason = f"adjacent_to_{_normalize(label_text)}"
                out[vi] = (True, reason)
                if verbose:
                    print(f"  [SPATIAL] \"{v_text}\" → adjacent to \"{label_text}\"")

    return out


# ═════════════════════════════════════════════════════════════════
# IMAGE PROCESSING
# ═════════════════════════════════════════════════════════════════

def _blur_region(image: np.ndarray, bbox, strength: int = 51, padding: int = 5):
    """Gaussian-blur the bounding-box region in-place."""
    pts = np.array(bbox, dtype=np.int32)
    x_min = max(0, pts[:, 0].min() - padding)
    y_min = max(0, pts[:, 1].min() - padding)
    x_max = min(image.shape[1], pts[:, 0].max() + padding)
    y_max = min(image.shape[0], pts[:, 1].max() + padding)

    k = strength if strength % 2 == 1 else strength + 1
    roi = image[y_min:y_max, x_min:x_max]
    if roi.size > 0:
        image[y_min:y_max, x_min:x_max] = cv2.GaussianBlur(roi, (k, k), 0)


def process_image(
    input_path: str | Path,
    output_path: str | Path,
    reader: easyocr.Reader | None = None,
    languages: list[str] | None = None,
    blur_strength: int = 51,
    padding: int = 5,
    verbose: bool = False,
) -> bool:
    """
    End-to-end pipeline: OCR → classify → blur → save.

    Returns True on success.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    if verbose:
        print(f"\nProcessing: {input_path}")
        print(f"  spaCy NER : {'yes' if HAS_SPACY else 'no (install spacy + en_core_web_sm for better accuracy)'}")

    # Load image.
    image = cv2.imread(str(input_path))
    if image is None:
        print(f"Error: cannot read image {input_path}", file=sys.stderr)
        return False

    # Initialise reader if not provided (batch callers pass one in).
    if reader is None:
        if languages is None:
            languages = ["en", "hi"]
        reader = easyocr.Reader(languages, verbose=False)

    # ── OCR ───────────────────────────────────────────────────────
    detections = reader.readtext(str(input_path))
    if verbose:
        print(f"  Detected {len(detections)} text regions")

    # ── First pass: independent classification ────────────────────
    classifications: list[tuple[bool, str]] = []
    for _bbox, text, _conf in detections:
        classifications.append(classify_text(text))

    # ── Second pass: spatial context ──────────────────────────────
    classifications = _apply_spatial_context(detections, classifications, verbose)

    # ── Blur ──────────────────────────────────────────────────────
    blur_count = 0
    keep_count = 0
    for i, (bbox, text, conf) in enumerate(detections):
        should_blur, reason = classifications[i]
        if should_blur:
            _blur_region(image, bbox, blur_strength, padding)
            blur_count += 1
            if verbose:
                print(f"  [BLUR] \"{text}\"  ({reason})")
        else:
            keep_count += 1
            if verbose:
                print(f"  [KEEP] \"{text}\"  ({reason})")

    # ── Save ──────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)
    if verbose:
        print(f"\n  Blurred {blur_count} | Kept {keep_count}")
        print(f"  Saved → {output_path}")

    return True


# ═════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Blur sensitive PII in Indian institutional screenshots.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  %(prog)s screenshot.jpg blurred.jpg
  %(prog)s screenshot.png blurred.png --verbose
  %(prog)s --dir ./inputs --output-dir ./outputs
  %(prog)s photo.jpg out.jpg --blur-strength 71
  %(prog)s photo.jpg out.jpg --languages en hi ta
""",
    )
    ap.add_argument("input", nargs="?", help="Input image path")
    ap.add_argument("output", nargs="?", help="Output image path")
    ap.add_argument("--dir", "-d", help="Process all images in a directory")
    ap.add_argument("--output-dir", "-o", help="Output directory (used with --dir)")
    ap.add_argument(
        "--blur-strength", "-b", type=int, default=51,
        help="Gaussian blur kernel size (default: 51, higher = stronger)",
    )
    ap.add_argument(
        "--padding", type=int, default=5,
        help="Extra pixels around each detected region (default: 5)",
    )
    ap.add_argument(
        "--languages", "-l", nargs="+", default=["en", "hi"],
        help="OCR languages (default: en hi)",
    )
    ap.add_argument("--verbose", "-v", action="store_true")

    args = ap.parse_args()

    # ── Batch mode ────────────────────────────────────────────────
    if args.dir:
        in_dir = Path(args.dir)
        out_dir = Path(args.output_dir or f"{args.dir}_blurred")
        out_dir.mkdir(parents=True, exist_ok=True)

        images = sorted(
            f for f in in_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            print(f"No images found in {in_dir}")
            return 1

        print(f"Processing {len(images)} images …")
        reader = easyocr.Reader(args.languages, verbose=False)

        for img in images:
            out_path = out_dir / f"blurred_{img.name}"
            process_image(
                img, out_path,
                reader=reader,
                blur_strength=args.blur_strength,
                padding=args.padding,
                verbose=args.verbose,
            )

        print(f"\nAll outputs → {out_dir}")
        return 0

    # ── Single-file mode ──────────────────────────────────────────
    if not args.input:
        ap.print_help()
        return 1

    inp = Path(args.input)
    if not inp.exists():
        print(f"Error: file not found: {inp}", file=sys.stderr)
        return 1

    out = Path(args.output) if args.output else inp.parent / f"blurred_{inp.name}"

    ok = process_image(
        inp, out,
        languages=args.languages,
        blur_strength=args.blur_strength,
        padding=args.padding,
        verbose=args.verbose,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())