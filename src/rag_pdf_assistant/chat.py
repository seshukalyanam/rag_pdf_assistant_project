from pathlib import Path

from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
from langchain_openai import ChatOpenAI

from .config import AppConfig
from .indexer import load_vector_store
from .prompts import QA_PROMPT


def build_retriever(index_dir: Path, config: AppConfig, use_reranker: bool = False):
    vector_store = load_vector_store(index_dir, config)
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": config.retrieval_k},
    )

    if use_reranker:
        if not config.cohere_api_key:
            print("COHERE_API_KEY not found. Continuing without reranking.")
            return retriever

        reranker = CohereRerank(
            model="rerank-english-v3.0",
            top_n=config.rerank_top_n,
            cohere_api_key=config.cohere_api_key,
        )
        return ContextualCompressionRetriever(
            base_retriever=retriever,
            base_compressor=reranker,
        )

    return retriever


def get_llm(config: AppConfig) -> ChatOpenAI:
    config.validate_openai()
    return ChatOpenAI(
        model=config.chat_model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )


def format_documents(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def answer_question(
    question: str,
    index_dir: Path,
    config: AppConfig,
    use_reranker: bool = False,
) -> str:
    retriever = build_retriever(index_dir, config, use_reranker=use_reranker)
    docs = retriever.invoke(question)

    if not docs:
        return "I could not find relevant information in the indexed PDFs."

    llm = get_llm(config)
    chain = create_stuff_documents_chain(llm=llm, prompt=QA_PROMPT)

    return chain.invoke(
        {
            "question": question,
            "context": docs,
        }
    )


def start_chat(index_dir: Path, config: AppConfig, use_reranker: bool = False) -> None:
    print("PDF RAG Assistant is ready. Type 'exit' to stop.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Chat ended.")
            break

        if not question:
            continue

        try:
            response = answer_question(
                question=question,
                index_dir=index_dir,
                config=config,
                use_reranker=use_reranker,
            )
            print(f"\nAssistant:\n{response}\n")
        except Exception as error:
            print(f"\nError: {error}\n")
