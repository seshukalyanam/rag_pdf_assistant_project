import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass
class AppConfig:
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    cohere_api_key: str | None = os.getenv("COHERE_API_KEY")

    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"

    chunk_size: int = 1000
    chunk_overlap: int = 150

    retrieval_k: int = 8
    rerank_top_n: int = 3

    temperature: float = 0.2
    max_tokens: int = 600

    def validate_openai(self) -> None:
        if not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Add it to your .env file before running the project."
            )
