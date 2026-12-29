def precision_at_k(retrieved, relevant, k):

    retrieved_k = retrieved[:k]

    relevant_count = sum(
        1 for doc in retrieved_k
        if doc in relevant
    )

    if not retrieved_k:
        return 0.0

    return relevant_count / len(retrieved_k)


def recall_at_k(retrieved, relevant, k):

    retrieved_k = retrieved[:k]

    relevant_count = sum(
        1 for doc in retrieved_k
        if doc in relevant
    )

    if not relevant:
        return 0.0

    return relevant_count / len(relevant)


def reciprocal_rank(retrieved, relevant):

    for rank, doc in enumerate(retrieved, start=1):

        if doc in relevant:
            return 1 / rank

    return 0.0


def evaluate_rag(test_data, k=4):

    results = []

    for item in test_data:

        retrieved = item["retrieved"]
        relevant = item["relevant"]

        precision = precision_at_k(
            retrieved, relevant, k
        )

        recall = recall_at_k(
            retrieved, relevant, k
        )

        mrr = reciprocal_rank(
            retrieved, relevant
        )

        results.append({
            "question": item["question"],
            "precision": precision,
            "recall": recall,
            "mrr": mrr
        })

    return results