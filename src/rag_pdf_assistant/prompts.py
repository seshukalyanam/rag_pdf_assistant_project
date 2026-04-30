from langchain_core.prompts import ChatPromptTemplate


QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a helpful document assistant. Answer only from the provided context. "
                "If the context does not contain the answer, say that the document does not provide enough information. "
                "Keep the answer clear, direct, and useful."
            ),
        ),
        (
            "human",
            (
                "Question:\n{question}\n\n"
                "Context:\n{context}\n\n"
                "Answer with a concise explanation followed by key points when helpful."
            ),
        ),
    ]
)
