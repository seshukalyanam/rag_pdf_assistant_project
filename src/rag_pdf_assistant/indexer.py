from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import AppConfig
from .pdf_loader import load_pdf_folder


def create_embeddings(config: AppConfig) -> OpenAIEmbeddings:
    config.validate_openai()
    return OpenAIEmbeddings(model=config.embedding_model)


def split_text(text: str, config: AppConfig) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


def build_vector_store(data_dir: Path, index_dir: Path, config: AppConfig) -> None:
    print(f"Reading PDFs from: {data_dir}")
    pdf_text = load_pdf_folder(data_dir)

    chunks = split_text(pdf_text, config)
    if not chunks:
        raise ValueError("No text chunks were created from the PDF content.")

    print(f"Created {len(chunks)} text chunks.")
    print("Creating embeddings and FAISS index...")

    embeddings = create_embeddings(config)
    vector_store = FAISS.from_texts(texts=chunks, embedding=embeddings)

    index_dir.parent.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(index_dir))

    print(f"Index saved to: {index_dir}")


def load_vector_store(index_dir: Path, config: AppConfig) -> FAISS:
    if not index_dir.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {index_dir}. Run `python main.py build` first."
        )

    embeddings = create_embeddings(config)
    return FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )
