import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_chroma import Chroma


from pathlib import Path

import shutil

TESSERACT_DIR = r"C:\Program Files\Tesseract-OCR"

os.environ["PATH"] = (
    TESSERACT_DIR + os.pathsep + os.environ.get("PATH", "")
)

# print("Tesseract:", shutil.which("tesseract"))

# Unstructured for document parsing
from unstructured.chunking.title import chunk_by_title

try:
    from multimodal.partition import partition_document, print_elements, validate_elements
    from multimodal.summarise import summarise_chunks
except ImportError:
    from partition import partition_document, print_elements, validate_elements
    from summarise import summarise_chunks


load_dotenv()

DOCUMENT_PATH = "../docs/stem.pdf"
CHROMA_DB_DIR = "chroma_db/chroma_multimodal_db"
EMBEDDING_MODEL = "gemini-embedding-2-preview"



def create_chunks_by_title(
    elements,
    max_characters: int = 1500,
    new_after_n_chars: int = 1200,
    combine_text_under_n_chars: int = 300,
):
    """Create intelligent chunks using title-based strategy."""
    print("🔨 Creating smart chunks...")

    chunks = chunk_by_title(
        elements,
        max_characters=max_characters,  # Hard limit per chunk
        new_after_n_chars=new_after_n_chars,  # Soft limit to start a new chunk
        combine_text_under_n_chars=combine_text_under_n_chars,  # Merge tiny sections
        multipage_sections=True,  # Keep sections intact across page breaks
        include_orig_elements=True,  # Preserve original Table/Image elements in metadata
        overlap=150,  # Overlap when splitting oversized elements
    )

    print(f"✅ Created {len(chunks)} chunks")
    return chunks


def create_vector_store(documents, persist_directory: str = CHROMA_DB_DIR) -> Chroma:
    """Embed summarised documents and persist them in ChromaDB."""
    print(f"🔮 Creating embeddings and storing in '{persist_directory}'...")

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )

    print(f"✅ Stored {len(documents)} documents in '{persist_directory}'")
    return vectorstore

# Create chunks


if __name__ == "__main__":
    doc_path = (Path(__file__).resolve().parent / DOCUMENT_PATH).resolve()
    elements = partition_document(doc_path)
    valid_elements = validate_elements(elements)
    # for idx,element in enumerate(valid_elements):
    #     print(f"partition {idx} - {element.to_dict()}")

    chunks = create_chunks_by_title(valid_elements)
    # print(chunks[7].metadata.orig_elements)
    # print(chunks[6].to_dict())
    documents = summarise_chunks(chunks)
    vectorstore = create_vector_store(documents)
    # for idx, doc in enumerate(documents, start=1):
    #     print(f"\n--- Document {idx} (tables={doc.metadata['has_tables']}, images={doc.metadata['has_images']}) ---")
    #     print(doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""))
    # for idx, chunk in enumerate(chunks):
    #     print(f"✅ Created {idx}: {chunk} chunks")
    # # All unique types
    # # set([str(type(chunk)) for chunk in chunks])
    # # View a single chunk
    
    # print(chunks[2].metadata.orig_elements[-1].to_dict())

