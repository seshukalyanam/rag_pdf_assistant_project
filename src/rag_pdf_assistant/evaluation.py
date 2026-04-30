from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import jaccard_score

from .chat import answer_question
from .config import AppConfig


SAMPLE_EVALUATION_DATA = [
    {
        "question": "What is the main topic of the document?",
        "expected_answer": "The document explains the main ideas, topics, and supporting details covered in the uploaded PDF content.",
    },
    {
        "question": "What are the most important points covered?",
        "expected_answer": "The answer should summarize the most relevant themes and supporting details from the PDF.",
    },
]


def jaccard_similarity(generated: str, expected: str) -> float:
    vectorizer = CountVectorizer(binary=True, stop_words="english")
    vectors = vectorizer.fit_transform([generated, expected]).toarray()

    if vectors.shape[1] == 0:
        return 0.0

    return float(jaccard_score(vectors[0], vectors[1], average="binary"))


def run_sample_evaluation(
    index_dir: Path,
    config: AppConfig,
    use_reranker: bool = False,
) -> None:
    scores: list[float] = []

    for item in SAMPLE_EVALUATION_DATA:
        question = item["question"]
        expected = item["expected_answer"]

        generated = answer_question(
            question=question,
            index_dir=index_dir,
            config=config,
            use_reranker=use_reranker,
        )

        score = jaccard_similarity(generated, expected)
        scores.append(score)

        print(f"Question: {question}")
        print(f"Generated Answer: {generated}")
        print(f"Expected Answer: {expected}")
        print(f"Similarity Score: {score:.2f}")
        print("-" * 80)

    print(f"Average Similarity Score: {np.mean(scores):.2f}")
