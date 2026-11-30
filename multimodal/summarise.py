import json
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI


def _extract_response_text(content) -> str:
    """Extract plain text from a LangChain AIMessage content (str or content-block list)."""
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
            if not isinstance(block, dict) or block.get("type") == "text"
        ).strip()
    return str(content).strip()


def content_types_seperator(chunk) -> dict:
    """Separate a chunk into its text, HTML tables, and base64 images."""
    orig_elements = getattr(getattr(chunk, "metadata", None), "orig_elements", None)
    elements = orig_elements if orig_elements else [chunk]

    text_parts = []
    tables = []
    images = []

    for el in elements:
        el_type = type(el).__name__
        if el_type == "Table":
            table_html = getattr(getattr(el, "metadata", None), "text_as_html", None)
            tables.append(table_html or el.text)
        elif el_type == "Image":
            image_b64 = getattr(getattr(el, "metadata", None), "image_base64", None)
            if image_b64:
                images.append(image_b64)
        else:
            if getattr(el, "text", None):
                text_parts.append(el.text)

    return {
        "text": "\n\n".join(text_parts).strip() or getattr(chunk, "text", ""),
        "tables": tables,
        "images": images,
    }


def summarise_by_ai(
    text: str,
    tables: list[str],
    images: list[str],
    model: str = "gemini-3.8-flash",
) -> str:
    """Use Gemini to generate a searchable summary combining text, tables, and images."""
    prompt_parts = [
        "You are creating a searchable description for document retrieval.\n"
        "Summarize the following content clearly, preserving all key facts, "
        "numbers, totals, names, and table/visual details.\n\n"
        f"Text Content:\n{text}\n"
    ]

    if tables:
        prompt_parts.append("Tables (HTML):")
        for idx, table_html in enumerate(tables, start=1):
            prompt_parts.append(f"--- Table {idx} ---\n{table_html}")

    message_content = [{"type": "text", "text": "\n".join(prompt_parts)}]

    for img_b64 in images:
        message_content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
            }
        )

    llm = ChatGoogleGenerativeAI(model=model, temperature=0)
    messages = [
        SystemMessage(content="You are a helpful assistant that summarizes multimodal document content accurately."),
        HumanMessage(content=message_content),
    ]
    response = llm.invoke(messages)
    return _extract_response_text(response.content)


def summarise_chunks(chunks, model: str = "gemini-4-hydrogen") -> list[Document]:
    """Process chunks into LangChain Documents, using AI summary when tables or images are present."""
    print("🧠 Processing and summarising chunks...")
    langchain_documents: list[Document] = []

    for idx, chunk in enumerate(chunks, start=1):
        separated = content_types_seperator(chunk)
        text = separated["text"]
        tables = separated["tables"]
        images = separated["images"]

        if tables or images:
            print(
                f"  -> Chunk {idx}: multimodal "
                f"({len(tables)} table(s), {len(images)} image(s)) — summarising with AI"
            )
            try:
                page_content = summarise_by_ai(text, tables, images, model=model)
            except Exception as exc:
                print(f"  ⚠️ AI summary failed for chunk {idx} ({exc}); falling back to raw text/tables")
                page_content = "\n\n".join([text, *tables]).strip()
        else:
            page_content = text

        doc = Document(
            page_content=page_content,
            metadata={
                "chunk_index": idx,
                "page_number": getattr(getattr(chunk, "metadata", None), "page_number", None),
                "has_tables": bool(tables),
                "has_images": bool(images),
                "original_content": json.dumps(
                    {
                        "raw_text": text,
                        "tables_html": tables,
                        "images_base64": images,
                    }
                ),
            },
        )
        langchain_documents.append(doc)

    print(f"✅ Prepared {len(langchain_documents)} LangChain Documents")
    return langchain_documents
