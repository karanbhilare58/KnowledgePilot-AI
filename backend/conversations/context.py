"""Bounded conversation context helpers for follow-up retrieval queries."""

from collections.abc import Callable, Sequence

from backend.conversations.schema import ConversationMessage


def build_conversation_retrieval_query(
    current_question: str,
    history: Sequence[ConversationMessage],
    *,
    max_query_characters: int = 2_000,
    max_history_messages: int = 4,
    max_query_tokens: int | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> str:
    """Add recent turns to a retrieval query without losing the current question.

    Conversation content is used only as lexical/semantic query context to help
    resolve follow-up references. It is not treated as evidence and is never
    used to construct authorization filters. The current question is preserved
    verbatim; old history is included only when it fits as complete messages.
    """

    question = current_question.strip()
    if not question:
        raise ValueError("current_question cannot be empty")
    if max_query_characters < len(question):
        raise ValueError("max_query_characters must fit the current question")
    if max_history_messages < 0:
        raise ValueError("max_history_messages cannot be negative")
    if (max_query_tokens is None) != (token_counter is None):
        raise ValueError("max_query_tokens and token_counter must be provided together")
    if max_query_tokens is not None and (
        isinstance(max_query_tokens, bool)
        or not isinstance(max_query_tokens, int)
        or max_query_tokens <= 0
    ):
        raise ValueError("max_query_tokens must be a positive integer")

    def count_tokens(query: str) -> int | None:
        if token_counter is None:
            return None
        token_count = token_counter(query)
        if isinstance(token_count, bool) or not isinstance(token_count, int):
            raise TypeError("token_counter must return a non-negative integer")
        if token_count < 0:
            raise ValueError("token_counter cannot return a negative token count")
        return token_count

    question_tokens = count_tokens(question)
    if (
        question_tokens is not None
        and max_query_tokens is not None
        and question_tokens > max_query_tokens
    ):
        raise ValueError(
            "current_question uses "
            f"{question_tokens} embedding tokens, exceeding the model limit of "
            f"{max_query_tokens}; shorten the question"
        )
    if not history or max_history_messages == 0:
        return question

    question_suffix = f"\nCurrent question: {question}"
    prefix = "Recent conversation context (for query disambiguation only):\n"
    available = max_query_characters - len(prefix) - len(question_suffix)
    if available <= 0:
        return question

    selected: list[str] = []
    for message in reversed(history[-max_history_messages:]):
        line = f"{message.role.title()}: {message.content.strip()}"
        addition = line if not selected else f"\n{line}"
        if len(addition) > available:
            break
        candidate = [*selected, line]
        candidate.reverse()
        candidate_query = prefix + "\n".join(candidate) + question_suffix
        candidate_tokens = count_tokens(candidate_query)
        if (
            candidate_tokens is not None
            and max_query_tokens is not None
            and candidate_tokens > max_query_tokens
        ):
            break
        selected.append(line)
        available -= len(addition)

    if not selected:
        return question

    selected.reverse()
    return prefix + "\n".join(selected) + question_suffix