from chain import rag_chain, retriever

REFUSAL_PHRASES = [
    "i don't know",
    "i do not know",
    "does not state",
    "does not mention",
    "doesn't state",
    "doesn't mention",
    "not provided in the context",
    "not in the context",
    "cannot determine",
    "can't determine",
    "unable to determine",
    "no information",
]

if __name__ == "__main__":
    while True:
        question = input("Please enter your question regarding Blue Bird 2024 annual report:  ").strip()
        if question.lower() in {"exit", "quit"}:
            break

        source_docs = retriever.invoke(question)
        answer = rag_chain.invoke(question)
        print(answer)

        if not any(phrase in answer.lower() for phrase in REFUSAL_PHRASES):
            pages = sorted({
                doc.metadata["page"] + 1
                for doc in source_docs
                if doc.metadata.get("page") is not None
            })
            print("Sources: pages", pages)









