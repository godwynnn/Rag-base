import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_chroma import Chroma


# Unstructured for document parsing
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title


load_dotenv()

DOCUMENT_PATH = "docs/stem.pdf"
CHROMA_DB_DIR = "chroma_db"
EMBEDDING_MODEL = "gemini-embedding-2-preview"


def get_embeddings() -> OpenAIEmbeddings:
    """Return the configured OpenAI embeddings model."""
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)


def ingest_pdf(pdf_path: str = DOCUMENT_PATH, db_dir: str = CHROMA_DB_DIR):
    """Load a PDF, split it into chunks, embed them, and persist to ChromaDB."""

    # 1. Load PDF pages
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    print(f"Loaded {len(pages)} pages from '{pdf_path}'")

    # 2. Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(pages)
    print(f"Split into {len(chunks)} chunks")

    # 3. Create embeddings and store in ChromaDB
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=db_dir,
        collection_metadata={"hnsw:space": "cosine"}
    )
    print(f"Stored {len(chunks)} embeddings in '{db_dir}'")

    return vectorstore


def retrieve_similar(query: str, k: int = 3, db_dir: str = CHROMA_DB_DIR):
    """Retrieve the top-k most similar document chunks from ChromaDB for a query."""
    vectorstore = Chroma(
        persist_directory=db_dir,
        embedding_function=get_embeddings(),
    )

    retriever = vectorstore.as_retriever(
            search_type="similarity_score_threshold",
        search_kwargs={"k": k,
        "score_threshold": 0.6
        })  

    docs = retriever.invoke(query)
    return docs
    # return vectorstore.similarity_search(query, k=k)


def generate_answer(query: str, docs: list) -> str:
    """Generate an answer to the query using the retrieved documents as context."""
    context = "\n\n".join(doc.page_content for doc in docs)
    combined_input = (
        "Based on the following documents, answer the user's question. "
        "If the answer is not in the documents, say so.\n\n"
        f"Documents:\n{context}\n\n"
        f"Question: {query}"
    )

    llm = ChatGoogleGenerativeAI(model="gemini-4-hydrogen")
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content=combined_input),
    ]
    response = llm.invoke(messages)
    if isinstance(response.content, list):
        return "\n".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in response.content
            if not isinstance(block, dict) or block.get("type") == "text"
        )
    return response.content


if __name__ == "__main__":

    if not os.path.exists(CHROMA_DB_DIR):
        ingest_pdf()

    user_query = input("Enter your query: ").strip()
    if user_query:
        results = retrieve_similar(user_query)
        for i, doc in enumerate(results, start=1):
            page = doc.metadata.get("page", "?")
            print(f"\n--- Result {i} (page {page}) ---")
            print(doc.page_content)

        answer = generate_answer(user_query, results)
        print("\n=== Answer ===")
        print(answer)


