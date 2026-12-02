import json
from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

CHROMA_DB_DIR = str(Path(__file__).resolve().parent.parent / "chroma_db" / "chroma_multimodal_db")
EMBEDDING_MODEL = "gemini-embedding-2-preview"
CHAT_MODEL = "gemini-4-hydrogen"


def _extract_response_text(content) -> str:
    """Extract plain text from a LangChain AIMessage content (str or content-block list)."""
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
            if not isinstance(block, dict) or block.get("type") == "text"
        ).strip()
    return str(content).strip()


def _build_combined_input(query: str, docs: list):
    """Build multimodal HumanMessage content from retrieved docs (text, tables, images) and query."""
    prompt_lines = [
        "Based on the following retrieved documents (which may include text, tables, and images), "
        "answer the user's question accurately. If the answer is not in the documents, say so.\n"
    ]
    images_b64 = []

    for idx, doc in enumerate(docs, start=1):
        prompt_lines.append(f"--- Document {idx} ---")
        raw_orig = doc.metadata.get("original_content")

        if raw_orig:
            orig = json.loads(raw_orig)
            if orig.get("raw_text"):
                prompt_lines.append(orig["raw_text"])
            for t_idx, table_html in enumerate(orig.get("tables_html", []), start=1):
                prompt_lines.append(f"[Table {t_idx} HTML]\n{table_html}")
            images_b64.extend(orig.get("images_base64", []))
        else:
            prompt_lines.append(doc.page_content)

        prompt_lines.append("")

    prompt_lines.append(f"Question: {query}")
    text_prompt = "\n".join(prompt_lines)

    if not images_b64:
        return text_prompt

    combined_input = [{"type": "text", "text": text_prompt}]
    for img_b64 in images_b64:
        combined_input.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
            }
        )
    return combined_input


def get_answer(db_dir: str = CHROMA_DB_DIR, k: int = 3) -> str:
    """Instantiate ChromaDB, prompt for a query, retrieve top-k chunks, and generate an answer."""
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=db_dir,
        embedding_function=embeddings,
    )

    query = input("Enter your query: ").strip()
    if not query:
        print("No query provided.")
        return ""

    docs = vectorstore.similarity_search(query, k=k)
    combined_input = _build_combined_input(query, docs)

    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0)
    messages = [
        SystemMessage(content="you are a helpful assistant"),
        HumanMessage(content=combined_input),
    ]
    response = llm.invoke(messages)
    print('Response :', response.content)
    answer = _extract_response_text(response.content)

    print("\n=== Answer ===")
    print(answer)
    return answer


if __name__ == "__main__":
    get_answer()
