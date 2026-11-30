from collections import Counter
from pathlib import Path
from unstructured.partition.pdf import partition_pdf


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
        infer_table_structure=True, # Keep tables as structured HTML, not jumbled text
        extract_image_block_types=["Image"], # Grab images found in the PDF
        extract_image_block_to_payload=True # Store images as base64 data you can actually use
    )
    
    print(f"✅ Extracted {len(elements)} elements")
    return elements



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



