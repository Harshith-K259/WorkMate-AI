from src.llm import chat_with_handbook as rag


def process_question(question, chat_history=None):
    """
    Process one employee question through the existing
    WorkMate AI RAG pipeline.

    Returns structured data suitable for FastAPI and React.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    if chat_history is None:
        chat_history = []

    if not isinstance(chat_history, list):
        raise ValueError("Chat history must be a list.")

    # Load resources if they have not already been initialized.
    rag.initialize_resources()

    # --------------------------------------------------
    # QUESTION REWRITING
    # --------------------------------------------------

    try:
        if rag.EVALUATION_MODE:
            search_question = question
        else:
            search_question = rag.rewrite_question(
                question,
                chat_history
            )

    except Exception as error:
        rag.emit_evaluation_result(
            answerable=None,
            answer="",
            source_pages=[],
            reason=str(error),
            status="llm_error"
        )

        return {
            "status": "llm_error",
            "answer": (
                "I couldn't process your question reliably. "
                "Please try again."
            ),
            "answerable": None,
            "reason": "Question rewriting failed.",
            "source_pages": [],
            "search_question": ""
        }

    # --------------------------------------------------
    # BM25 KEYWORD SEARCH
    # --------------------------------------------------

    query_tokens = rag.tokenize(search_question)

    bm25_scores = rag.bm25.get_scores(query_tokens)

    bm25_indices = bm25_scores.argsort()[::-1][
        :rag.TOP_K_BM25
    ]

    # --------------------------------------------------
    # GENERATE QUERY EMBEDDING
    # --------------------------------------------------

    question_embedding = rag.model.encode(
        [search_question]
    ).tolist()

    # --------------------------------------------------
    # SEMANTIC SEARCH
    # --------------------------------------------------

    total_chunks = rag.collection.count()

    if total_chunks == 0:
        answer = (
            "I couldn't find relevant information "
            "in the employee handbook."
        )

        rag.emit_evaluation_result(
            answerable=False,
            answer=answer,
            source_pages=[],
            reason="The handbook database is empty.",
            status="no_relevant_evidence"
        )

        return {
            "status": "no_relevant_evidence",
            "answer": answer,
            "answerable": False,
            "reason": "The handbook database is empty.",
            "source_pages": [],
            "search_question": search_question
        }

    semantic_results = rag.collection.query(
        query_embeddings=question_embedding,
        n_results=total_chunks
    )

    all_semantic_ids = semantic_results["ids"][0]
    all_semantic_distances = semantic_results["distances"][0]

    semantic_distance_by_id = dict(
        zip(
            all_semantic_ids,
            all_semantic_distances
        )
    )

    # --------------------------------------------------
    # INITIAL RELEVANCE CHECK
    # --------------------------------------------------

    best_semantic_distance = min(all_semantic_distances)

    if best_semantic_distance >= rag.DISTANCE_THRESHOLD:
        answer = (
            "I couldn't find relevant information "
            "in the employee handbook."
        )

        rag.emit_evaluation_result(
            answerable=False,
            answer=answer,
            source_pages=[],
            reason="No relevant handbook evidence was retrieved.",
            status="no_relevant_evidence"
        )

        return {
            "status": "no_relevant_evidence",
            "answer": answer,
            "answerable": False,
            "reason": "No relevant handbook evidence was retrieved.",
            "source_pages": [],
            "search_question": search_question
        }

    semantic_ids = all_semantic_ids[
        :rag.TOP_K_SEMANTIC
    ]

    # --------------------------------------------------
    # RECIPROCAL RANK FUSION
    # --------------------------------------------------

    rrf_scores = {}

    for rank, index in enumerate(bm25_indices, start=1):
        chunk_id = rag.chunk_ids[index]

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (60 + rank)
        )

    for rank, chunk_id in enumerate(semantic_ids, start=1):
        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (60 + rank)
        )

    # --------------------------------------------------
    # INDIVIDUAL RELEVANCE FILTERING
    # --------------------------------------------------

    filtered_rrf_scores = {}

    for chunk_id, score in rrf_scores.items():
        distance = semantic_distance_by_id.get(chunk_id)

        if (
            distance is not None
            and distance < rag.DISTANCE_THRESHOLD
        ):
            filtered_rrf_scores[chunk_id] = score

    # --------------------------------------------------
    # RANK FILTERED CHUNKS
    # --------------------------------------------------

    ranked_chunks = sorted(
        filtered_rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    top_chunks = ranked_chunks[:rag.TOP_K_FINAL]

    # --------------------------------------------------
    # PREPARE RELEVANT CHUNKS
    # --------------------------------------------------

    relevant_chunks = []

    for chunk_id, score in top_chunks:
        chunk = rag.chunk_lookup.get(chunk_id)

        if chunk is not None:
            relevant_chunks.append({
                "id": chunk["id"],
                "text": chunk["text"],
                "page": chunk["page"],
                "distance": semantic_distance_by_id[chunk_id],
                "rrf_score": score
            })

    if not relevant_chunks:
        answer = (
            "I couldn't find relevant information "
            "in the employee handbook."
        )

        rag.emit_evaluation_result(
            answerable=False,
            answer=answer,
            source_pages=[],
            reason=(
                "No relevant chunks remained after "
                "retrieval filtering."
            ),
            status="no_relevant_evidence"
        )

        return {
            "status": "no_relevant_evidence",
            "answer": answer,
            "answerable": False,
            "reason": (
                "No relevant chunks remained after "
                "retrieval filtering."
            ),
            "source_pages": [],
            "search_question": search_question
        }

    # --------------------------------------------------
    # BUILD HANDBOOK CONTEXT
    # --------------------------------------------------

    context_parts = []

    for chunk in relevant_chunks:
        context_parts.append(
            f"\nPage {chunk['page']}:\n"
            f"{chunk['text']}\n"
        )

    context = "\n".join(context_parts)

    source_pages = sorted(
        set(
            chunk["page"]
            for chunk in relevant_chunks
        )
    )

    # --------------------------------------------------
    # EVIDENCE CHECK + ANSWER GENERATION
    # --------------------------------------------------

    try:
        (
            evidence_is_sufficient,
            evidence_reason,
            answer
        ) = rag.generate_grounded_response(
            question,
            search_question,
            context
        )

    except Exception as error:
        rag.emit_evaluation_result(
            answerable=None,
            answer="",
            source_pages=source_pages,
            reason=str(error),
            status="llm_error"
        )

        return {
            "status": "llm_error",
            "answer": (
                "I couldn't verify the handbook evidence "
                "or generate a reliable answer. Please try again."
            ),
            "answerable": None,
            "reason": "Grounded answer generation failed.",
            "source_pages": source_pages,
            "search_question": search_question
        }

    # --------------------------------------------------
    # SAVE FAITHFULNESS SAMPLE
    # --------------------------------------------------

    rag.save_faithfulness_sample(
        question,
        search_question,
        context,
        answer
    )

    # --------------------------------------------------
    # EVALUATION OUTPUT
    # --------------------------------------------------

    rag.emit_evaluation_result(
        answerable=evidence_is_sufficient,
        answer=answer,
        source_pages=source_pages,
        reason=evidence_reason,
        status="ok"
    )

    # --------------------------------------------------
    # SAVE CONVERSATION HISTORY
    # --------------------------------------------------

    if not rag.EVALUATION_MODE:
        chat_history.append({
            "role": "user",
            "content": question
        })

        chat_history.append({
            "role": "assistant",
            "content": answer
        })

    return {
        "status": "ok",
        "answer": answer,
        "answerable": evidence_is_sufficient,
        "reason": evidence_reason,
        "source_pages": source_pages,
        "search_question": search_question
    }
