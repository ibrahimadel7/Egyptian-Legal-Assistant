import re

# Separate retrieval-only normalization helper. Original legal text is never modified.
_TRANSLATION = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا",
})
_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def normalize_arabic_for_retrieval(text: str) -> str:
    """Normalize Arabic forms for matching without modifying evidence text."""
    text = (text or "").translate(_TRANSLATION).translate(_DIGITS).replace("ـ", "")
    text = _DIACRITICS.sub("", text)
    return re.sub(r"\s+", " ", text).strip()
