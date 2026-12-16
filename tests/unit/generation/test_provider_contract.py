from backend.generation.parsing import parse_generated_answer
from backend.generation.prompts import build_generation_messages
from backend.generation.providers import (
    ChatCompletionChunk,
    ChatCompletionProvider,
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from backend.generation.schema import EvidenceContext, EvidencePassage


class FakeChatCompletionProvider:
    """Deterministic provider fake; does not access the network."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.requests: list[ChatCompletionRequest] = []

    def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.requests.append(request)
        return ChatCompletionResponse(
            content=self.content,
            model="fake-model",
            finish_reason="stop",
            provider="fake",
        )

    def stream(self, request: ChatCompletionRequest):
        self.requests.append(request)
        yield ChatCompletionChunk(content=self.content, model="fake-model", provider="fake")
        yield ChatCompletionChunk(model="fake-model", finish_reason="stop", provider="fake")


def test_fake_provider_satisfies_provider_contract_and_round_trips_answer():
    passage = EvidencePassage(
        evidence_id="chunk-4",
        rank=1,
        filename="manual.pdf",
        citation="manual.pdf, p. 3",
        page_number=3,
        text="The worker retries a failed request twice.",
    )
    context = EvidenceContext(
        question="How many retries are configured?",
        passages=[passage],
        included_characters=len(passage.text),
        excluded_passages=0,
    )
    fake_provider = FakeChatCompletionProvider(
        '{"status":"answered","claims":[{"text":"Two retries are configured.",'
        '"evidence_ids":["chunk-4"]}],"abstention_reason":null}'
    )

    assert isinstance(fake_provider, ChatCompletionProvider)
    request = ChatCompletionRequest(messages=build_generation_messages(context))
    completion = fake_provider.complete(request)
    answer = parse_generated_answer(completion)

    assert len(fake_provider.requests) == 1
    assert fake_provider.requests[0] == request
    assert answer.claims[0].evidence_ids == ["chunk-4"]
