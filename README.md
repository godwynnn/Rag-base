# RAG Document Processing System

A Python-based Retrieval-Augmented Generation (RAG) application designed to extract, process, and retrieve information from documents, particularly PDF files. Built with **LangChain**, **Unstructured.io**, and **Tesseract OCR**, the system provides a foundation for intelligent document processing, semantic search, and AI-powered question answering.

## Features

- **Document Extraction:** Extract text and content from PDF files using Unstructured.io.
- **OCR Integration:** Process scanned documents and image-based PDFs using Tesseract OCR.
- **PDF Processing:** Leverage Poppler utilities for PDF rendering and processing.
- **Text Chunking:** Split extracted content into manageable chunks using LangChain.
- **RAG Pipeline:** Prepare document content for embedding, vector storage, and contextual retrieval.
- **Semantic Search:** Retrieve relevant document content based on user queries.

## Tech Stack

- Python
- LangChain
- Unstructured.io
- Tesseract OCR
- Poppler Utilities
- PyMuPDF
- FastAPI (API implementation)

## Prerequisites

Ensure you have the following installed:

- Python 3.10+
- Tesseract OCR
- Poppler
- Git

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/your-username/rag-doc-extract.git
cd rag-doc-extract
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

Activate it:

Windows:
```bash
venv\Scripts\activate
```

Linux/macOS:
```bash
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure environment variables**

Create a `.env` file and add the required API keys and configuration variables.

## OCR Configuration

Ensure Tesseract OCR and Poppler are installed and accessible through your system PATH.

Verify Tesseract:

```bash
tesseract --version
```

## Usage

Run the document processing application:

```bash
python main.py
```

The application processes documents through an extraction and text-processing pipeline, preparing their contents for downstream RAG operations.

## RAG Workflow

```text
PDF Upload
    ↓
Document Extraction
    ↓
OCR Processing (if required)
    ↓
Text Cleaning & Chunking
    ↓
Embedding Generation
    ↓
Vector Storage
    ↓
Semantic Retrieval
    ↓
LLM Response Generation
```

## Deployment

The application can be containerized using Docker, with Tesseract OCR and Poppler installed as system-level dependencies. This makes it suitable for deployment on platforms such as Render and Railway.

## Future Improvements

- Support for additional document formats.
- Advanced semantic and hybrid search.
- Document-level metadata filtering.
- Improved retrieval with reranking.
- Multi-document conversational querying.


## Project Structure

- `main.py` — Standard text RAG pipeline: loads `docs/stem.pdf`, embeds chunks into `chroma_db/`, retrieves relevant chunks, and generates answers.
- `multimodal/partition.py` — `hi_res` PDF partitioning (`partition_document`) and element classification validation (`validate_elements`) to fix misclassified `Title`, `NarrativeText`, `Text`, and `ListItem` elements.
- `multimodal/summarise.py` — Separates chunk content types (`content_types_seperator`) and summarises multimodal chunks containing tables or images (`summarise_by_ai`, `summarise_chunks`) into LangChain `Document`s.
- `multimodal/multimodal_main.py` — Orchestrates the multimodal pipeline: partition → validate → title-based chunking (`chunk_by_title`) → summarise.

## Setup

1. **Activate the virtual environment**
   ```bash
   venv\Scripts\activate
   ```
2. **Configure `.env`**
   ```env
   GOOGLE_API_KEY=your_google_api_key
   ```
3. **System dependencies (for `hi_res` multimodal partitioning)**
   - **Tesseract OCR** (e.g. `C:\Program Files\Tesseract-OCR`) and **Poppler** on `PATH`.

## Usage

**Standard RAG (`main.py`):**
```bash
python main.py
```

**Multimodal Pipeline (`multimodal/multimodal_main.py`):**
```bash
python multimodal/multimodal_main.py
```


## License

This project is available for educational and development purposes. Add your preferred open-source license as needed.

