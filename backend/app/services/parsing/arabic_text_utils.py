"""
Arabic text processing and quality assessment utilities.

Provides conservative Arabic text normalization, language detection, and OCR
quality heuristics while preserving legal meaning, Eastern/Western digits,
and document fidelity.
"""

import re
import logging

logger = logging.getLogger(__name__)

# Arabic Unicode range (Arabic, Arabic Supplement, Arabic Extended-A, Arabic Presentation Forms)
ARABIC_CHAR_PATTERN = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
TATWEEL_PATTERN = re.compile(r"\u0640+")
EXCESSIVE_SPACE_PATTERN = re.compile(r"[ \t]{2,}")
EXCESSIVE_NEWLINE_PATTERN = re.compile(r"\n{3,}")

# Article marker variants we treat as meaningful content
ARTICLE_MARKER_PATTERN = re.compile(r"(?:مادة|المادة|بند|فقرة|فصل|باب)")


def detect_arabic(text: str) -> bool:
    """Return True if text contains significant Arabic content."""
    if not text:
        return False
    arabic_matches = ARABIC_CHAR_PATTERN.findall(text)
    total_alpha = sum(1 for c in text if c.isalpha())
    if total_alpha == 0:
        return len(arabic_matches) > 0
    return (len(arabic_matches) / total_alpha) > 0.3


def arabic_density(text: str) -> float:
    """
    Compute the ratio of Arabic characters to total alphabetic characters.

    Returns 0.0 for empty/whitespace-only text.
    Returns 1.0 for pure Arabic text.
    Values < 0.25 in an Arabic document indicate corruption or wrong font mapping.
    """
    if not text or not text.strip():
        return 0.0
    arabic_count = len(ARABIC_CHAR_PATTERN.findall(text))
    alpha_count = sum(1 for c in text if c.isalpha())
    if alpha_count == 0:
        return 0.0
    return arabic_count / alpha_count


def normalize_arabic(text: str) -> str:
    """Conservatively normalize Arabic text for indexing and prompt context.

    Rules:
    1. Remove Tatweel (Kashida).
    2. Consolidate excessive spaces and newlines.
    3. Preserve Western digits (0-9) and Eastern Arabic digits (٠-٩) as-is.
    4. Preserve punctuation, legal symbols, and original article wording.
    """
    if not text:
        return ""

    cleaned = text
    # Remove Tatweel (kashida)
    cleaned = TATWEEL_PATTERN.sub("", cleaned)

    # Normalize excessive spacing
    cleaned = EXCESSIVE_SPACE_PATTERN.sub(" ", cleaned)
    cleaned = EXCESSIVE_NEWLINE_PATTERN.sub("\n\n", cleaned)

    # Strip whitespace per line while preserving lines
    lines = [line.strip() for line in cleaned.splitlines()]
    return "\n".join(lines).strip()


def normalize_article_markers(text: str) -> str:
    """
    Pre-normalize article heading variants into a canonical form before parsing.

    Handles EasyOCR RTL artifact: 'مادة )٤(' → 'مادة (٤)'
    Handles split line: 'مادة\\n(62)' → 'مادة (62)'
    Handles missing space: 'مادة62' → 'مادة 62'

    This runs ONCE before chunking — not on individual tokens.
    """
    if not text:
        return text

    # Fix flipped parentheses: 'مادة )N(' → 'مادة (N)' (EasyOCR RTL artifact)
    text = re.sub(
        r"(مادة|المادة)\s*\)\s*([٠-٩0-9]+)\s*\(",
        lambda m: f"{m.group(1)} ({m.group(2)})",
        text
    )

    # Fix split article+number across a line break: 'مادة\n62' → 'مادة 62'
    text = re.sub(
        r"(مادة|المادة)\s*\n\s*(\(?\s*[٠-٩0-9]+\s*\)?)",
        lambda m: f"{m.group(1)} {m.group(2).strip()}",
        text
    )

    # Fix missing space: 'مادة62' → 'مادة 62'
    text = re.sub(
        r"(مادة|المادة)([٠-٩0-9])",
        r"\1 \2",
        text
    )

    return text


def normalize_arabic_query(query: str) -> str:
    """Normalize Arabic search query for better BM25/Vector retrieval matching.

    Normalizes alef variants (أ/إ/آ → ا) and teh marbuta (ة → ه) ONLY for query matching,
    without mutating the stored text.
    """
    if not query:
        return ""

    q = query.strip()
    q = TATWEEL_PATTERN.sub("", q)
    # Normalize Alef variants
    q = re.sub(r"[أإآ]", "ا", q)
    # Normalize Teh Marbuta
    q = re.sub(r"ة\b", "ه", q)
    # Remove diacritics (tashkeel)
    q = re.sub(r"[\u064B-\u0652]", "", q)

    return " ".join(q.split())


def legal_synonyms(query: str) -> str:
    """Official wording related to a formal or Egyptian question, without the question itself.

    Covers:
    - Procurement: direct order, limited practice, tender, negotiation
    - Sales/Leasing: sale, rental, scrapping, asset disposal
    - Financial authority: approvals, signatures, limits
    - Contracts: guarantees, bonds, penalties
    - Committees: approval bodies, competent authority
    """
    if not query:
        return ""
    q_norm = query.lower()
    expansions = []

    # ── Procurement methods ──────────────────────────────────────────────────
    if any(kw in q_norm for kw in ["مباشر", "الامر المباشر", "بالمباشر", "امر مباشر"]):
        expansions.append("الإسناد بالأمر المباشر التعاقد المباشر")
    if any(kw in q_norm for kw in ["ممارس", "ممارسة", "ممارسه"]):
        expansions.append("الممارسة المحدودة لجنة الممارسة التفاوض")
    if any(kw in q_norm for kw in ["مناقص", "مناقصه"]):
        expansions.append("المناقصة المحدودة المناقصة العامة دعوة الموردين المقاولين")
    if any(kw in q_norm for kw in ["تفاوض", "تفاوضية"]):
        expansions.append("التفاوض المحدود لجنة التفاوض")
    if any(kw in q_norm for kw in ["موردين", "مورد", "مقاولين", "مقاول"]):
        expansions.append("الموردون والمقاولون أصحاب العروض المتنافسون")

    # ── Sales & asset disposal ───────────────────────────────────────────────
    if any(kw in q_norm for kw in ["بيع", "تخريد", "تصفية", "تكهين"]):
        expansions.append("البيع أو التأجير التصرف في الأصول التكهين المزايدة")
    if any(kw in q_norm for kw in ["ايجار", "تاجير", "تأجير", "إيجار"]):
        expansions.append("البيع أو التأجير استغلال الأصول عقد الإيجار")
    if any(kw in q_norm for kw in ["أصول", "أصل", "معدات", "آلات", "مواد"]):
        expansions.append("الأصول والمعدات والمواد القابلة للتصرف")

    # ── Financial authority & approvals ─────────────────────────────────────
    if any(kw in q_norm for kw in ["صلاحي", "سلط", "يمضي", "يعتمد", "موافق", "اعتماد", "توقيع"]):
        expansions.append("السلطة المختصة الاعتماد الموافقة النصاب المالي جدول الصلاحيات المالية")
    if any(kw in q_norm for kw in ["حدود", "نصاب", "ميزانية", "كام", "مبلغ", "قيمة"]):
        expansions.append("الحدود المالية النصاب المالي للاعتماد جدول الصلاحيات المالية")

    # ── Contracts & guarantees ───────────────────────────────────────────────
    if any(kw in q_norm for kw in ["ضمان", "ضمانات", "كفالة", "كفالات"]):
        expansions.append("اشتراطات الضمانات والكفالات والغرامات خطاب الضمان")
    if any(kw in q_norm for kw in ["غرامة", "غرامات", "تأخير", "جزائي"]):
        expansions.append("غرامات التأخير الجزاءات العقدية")
    if any(kw in q_norm for kw in ["عقد", "عقود", "تعاقد", "اتفاقية"]):
        expansions.append("إبرام العقود والاتفاقيات شروط التعاقد المحاضر")

    # ── Committees & approvals ───────────────────────────────────────────────
    if any(kw in q_norm for kw in ["لجنة", "لجان", "مجلس"]):
        expansions.append("اللجان والسلطات المختصة في الاعتماد والإسناد لجنة الشراء")

    return " ".join(expansions)




def is_corrupted_arabic(text: str) -> bool:
    """
    Detect if the extracted Arabic text is corrupted or missing.

    A page is considered corrupted if ANY of these conditions hold:
    1. Text is empty or shorter than 80 characters (too little for a meaningful page).
    2. Arabic character density < 25% in a document that should be Arabic-primary.
    3. Latin character ratio > 8% (indicates reversed/garbled font mapping).
    4. Junk symbol ratio > 8%.
    5. Contains no Arabic word characters at all.
    """
    if not text or len(text.strip()) < 80:
        return True

    total_chars = len(text)

    # Check 1: Arabic density — must be > 25% for a meaningful Arabic page
    density = arabic_density(text)
    if density < 0.25:
        # Exception: allow low density if there are clear article markers
        has_markers = bool(ARTICLE_MARKER_PATTERN.search(text))
        if not has_markers:
            return True

    # Check 2: Latin character ratio — >8% in Arabic text is suspicious
    latin_chars = sum(1 for c in text if c.isascii() and c.isalpha())
    latin_ratio = latin_chars / total_chars
    if latin_ratio > 0.08:
        return True

    # Check 3: Junk symbol ratio
    junk_matches = re.findall(r"[^\w\s\.\,\;\:\-\(\)\[\]\%\/\"\'\'،؛؟!\u0600-\u06FF0-9]", text)
    junk_ratio = len(junk_matches) / total_chars
    if junk_ratio > 0.08:
        return True

    return False


def assess_ocr_quality(text: str) -> float:
    """Assess OCR quality for an Arabic page (0.0 to 1.0).

    Detects suspicious character sequences, isolated hamzas, or high non-printable ratios.
    """
    if not text or len(text.strip()) == 0:
        return 0.0

    total_chars = len(text)
    if total_chars < 20:
        return 0.3

    # Suspicious isolated diacritics or broken ligatures
    isolated_hamza_count = len(re.findall(r"\s[\u0621]\s", text))
    junk_symbol_count = len(re.findall(r"[^\w\s\.\,\;\:\-\(\)\[\]\%\/\"\'،؛؟!\u0600-\u06FF]", text))

    penalty = (isolated_hamza_count * 0.05) + (junk_symbol_count / total_chars * 0.5)
    score = max(0.1, min(1.0, 1.0 - penalty))
    return round(score, 2)
