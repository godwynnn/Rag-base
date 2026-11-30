import re
from collections import Counter
from pathlib import Path
from unstructured.documents.elements import ListItem, NarrativeText, Text, Title
from unstructured.partition.pdf import partition_pdf

_LIST_PREFIX_RE = re.compile(r"^(?:[•●◦▪\-\*]\s+|o\s+(?=[A-Z])|\d+[\.\)]\s+)")
_TRAILING_CONTINUATION_WORDS = {
    "a", "an", "and", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"
}
_MINOR_WORDS = _TRAILING_CONTINUATION_WORDS | {"&", "vs", "via", "from", "into"}


def partition_document(file_path: str | Path, strategy: str = "hi_res"):
    """Partition a PDF into atomic Unstructured elements (titles, text, lists, etc.).

    Note: strategy='hi_res' (for OCR, tables, and image blocks) requires Tesseract OCR
    and Poppler installed on PATH. Defaults to 'fast' which uses pdfminer directly.
    # """
    # kwargs = {"filename": str(file_path), "strategy": strategy}
    # if strategy == "hi_res":
    #     kwargs.update(
    #         infer_table_structure=True,
    #         extract_image_block_types=["Image"],
    #         extract_image_block_to_payload=True,
    #     )
    print(f"📄 Partitioning document: {file_path}")
    
    elements = partition_pdf(
        filename=file_path,  # Path to your PDF file
        strategy=strategy, # Use the most accurate (but slower) processing method of extraction
        include_page_breaks=True,
        infer_table_structure=True, # Keep tables as structured HTML, not jumbled text
        extract_image_block_types=["Image"], # Grab images found in the PDF
        extract_image_block_to_payload=True # Store images as base64 data you can actually use
    )
    
    print(f"✅ Extracted {len(elements)} elements")
    return elements


def _is_list_item(text: str) -> bool:
    return bool(_LIST_PREFIX_RE.match(text))


def _is_likely_sentence(text: str) -> bool:
    words = text.split()
    if len(words) > 10 or len(text) > 80:
        return True
    if text.endswith((".", "!", "?", ",", ";", ":")):
        return True
    if words and words[-1].lower() in _TRAILING_CONTINUATION_WORDS:
        return True
    return False


def _is_likely_title(text: str) -> bool:
    if not text or text[0].islower() or text[0].isdigit():
        return False
    if _is_likely_sentence(text):
        return False

    words = text.split()
    if not (1 <= len(words) <= 8 and len(text) <= 65):
        return False

    significant = [
        w.strip("()[]{}\"'")
        for w in words
        if w.strip("()[]{}\"'").lower() not in _MINOR_WORDS
    ]
    if not significant:
        return False

    capitalized = sum(1 for w in significant if w and w[0].isupper())
    return (capitalized / len(significant)) >= 0.7


def validate_elements(elements, verbose: bool = True):
    """Validate and fix misclassified Title, NarrativeText, Text, and ListItem elements."""
    validated = []
    fixes = 0

    for el in elements:
        if not isinstance(el, (Title, NarrativeText, Text, ListItem)):
            validated.append(el)
            continue

        text = (el.text or "").strip()
        old_type = type(el).__name__
        new_cls = None

        if _is_list_item(text):
            if not isinstance(el, ListItem):
                new_cls = ListItem
        elif isinstance(el, Title):
            if _is_likely_sentence(text):
                new_cls = NarrativeText
        elif isinstance(el, (NarrativeText, Text)):
            if _is_likely_title(text):
                new_cls = Title

        if new_cls is not None:
            fixed_el = new_cls(text=el.text, metadata=el.metadata)
            validated.append(fixed_el)
            fixes += 1
            if verbose:
                preview = text[:70] + ("..." if len(text) > 70 else "")
                print(f"🔄 Reclassified [{old_type} -> {new_cls.__name__}]: {preview!r}")
        else:
            validated.append(el)

    if verbose:
        print(f"✅ Element validation complete ({fixes} reclassified)")
    return validated



def print_elements(elements) -> None:
    """Print summary counts and details for each partitioned atomic element."""
    type_counts = Counter(type(el).__name__ for el in elements)
    print(f"Total atomic elements: {len(elements)}")
    print("Element breakdown:", dict(type_counts))

    for i, el in enumerate(elements, start=1):
        el_type = type(el).__name__
        page = getattr(el.metadata, "page_number", "?")
        print(f"\n--- Element {i} [{el_type}] (page {page}) ---")
        print(el)



