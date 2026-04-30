import argparse
from pathlib import Path

from src.rag_pdf_assistant.chat import answer_question, start_chat
from src.rag_pdf_assistant.config import AppConfig
from src.rag_pdf_assistant.evaluation import run_sample_evaluation
from src.rag_pdf_assistant.indexer import build_vector_store


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PDF RAG Assistant")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Create a FAISS index from local PDFs")
    build_parser.add_argument("--data-dir", default="data", help="Folder containing PDF files")
    build_parser.add_argument("--index-dir", default="vector_store/faiss_index", help="Folder to save FAISS index")

    ask_parser = subparsers.add_parser("ask", help="Ask one question against the saved index")
    ask_parser.add_argument("question", help="Question to ask")
    ask_parser.add_argument("--index-dir", default="vector_store/faiss_index", help="Folder containing FAISS index")
    ask_parser.add_argument("--rerank", action="store_true", help="Use Cohere reranking if COHERE_API_KEY is set")

    chat_parser = subparsers.add_parser("chat", help="Start an interactive terminal chat")
    chat_parser.add_argument("--index-dir", default="vector_store/faiss_index", help="Folder containing FAISS index")
    chat_parser.add_argument("--rerank", action="store_true", help="Use Cohere reranking if COHERE_API_KEY is set")

    eval_parser = subparsers.add_parser("evaluate", help="Run sample evaluation questions")
    eval_parser.add_argument("--index-dir", default="vector_store/faiss_index", help="Folder containing FAISS index")
    eval_parser.add_argument("--rerank", action="store_true", help="Use Cohere reranking if COHERE_API_KEY is set")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = AppConfig()

    if args.command == "build":
        build_vector_store(
            data_dir=Path(args.data_dir),
            index_dir=Path(args.index_dir),
            config=config,
        )

    elif args.command == "ask":
        response = answer_question(
            question=args.question,
            index_dir=Path(args.index_dir),
            config=config,
            use_reranker=args.rerank,
        )
        print(response)

    elif args.command == "chat":
        start_chat(
            index_dir=Path(args.index_dir),
            config=config,
            use_reranker=args.rerank,
        )

    elif args.command == "evaluate":
        run_sample_evaluation(
            index_dir=Path(args.index_dir),
            config=config,
            use_reranker=args.rerank,
        )


if __name__ == "__main__":
    main()
