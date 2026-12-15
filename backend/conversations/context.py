"""Bounded conversation context helpers for follow-up retrieval queries."""

from collections.abc import Sequence

from backend.conversations.schema import ConversationMessage


def build_conversation_retrieval_query(
    current_question: str,
    history: Sequence[ConversationMessage],
    *,
    max_query_characters: int = 2_000,
    max_history_messages: int = 4,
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
        selected.append(line)
        available -= len(addition)

    if not selected:
        return question

    selected.reverse()
    return prefix + "\n".join(selected) + question_suffix