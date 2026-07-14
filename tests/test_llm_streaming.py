from types import SimpleNamespace

import app.services.llm_service as llm_service


def _drain(stream):
    iterator = iter(stream)
    parts = []
    while True:
        try:
            parts.append(next(iterator))
        except StopIteration as stopped:
            return "".join(parts), stopped.value


def _chunk(content=None, finish_reason=None, completion_tokens=None):
    usage = (
        SimpleNamespace(completion_tokens=completion_tokens)
        if completion_tokens is not None
        else None
    )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
    )


def test_complete_provider_stream_returns_content_and_stop_diagnostics(monkeypatch):
    captured = {}

    class FakeClient:
        def chat_completion(self, **kwargs):
            captured.update(kwargs)
            return iter(
                [
                    _chunk("Complete "),
                    _chunk("answer."),
                    _chunk(finish_reason="stop", completion_tokens=7),
                ]
            )

    monkeypatch.setattr(llm_service.settings, "E2E_TEST_MODE", False)
    monkeypatch.setattr(llm_service, "_client", FakeClient())

    content, diagnostics = _drain(
        llm_service.stream_answer(["Grounded context"], "Question?")
    )

    assert content == "Complete answer."
    assert diagnostics.finish_reason == "stop"
    assert diagnostics.completion_status == "completed"
    assert diagnostics.generated_token_count == 7
    assert diagnostics.generated_token_count_source == "provider_usage"
    assert diagnostics.stream_event_count == 3
    assert diagnostics.accumulated_output_character_count == len(content)
    assert diagnostics.prompt_character_count > 0
    assert diagnostics.prompt_token_estimate > 0
    assert captured["max_tokens"] == llm_service.DEFAULT_OUTPUT_TOKEN_LIMIT
    assert captured["stream_options"] == {"include_usage": True}


def test_length_limited_provider_stream_is_reported_as_interrupted(monkeypatch):
    class FakeClient:
        def chat_completion(self, **_kwargs):
            return iter(
                [
                    _chunk("Partial response"),
                    _chunk(finish_reason="length", completion_tokens=512),
                ]
            )

    monkeypatch.setattr(llm_service.settings, "E2E_TEST_MODE", False)
    monkeypatch.setattr(llm_service, "_client", FakeClient())

    content, diagnostics = _drain(
        llm_service.stream_answer(["Grounded context"], "Question?")
    )

    assert content == "Partial response"
    assert diagnostics.finish_reason == "length"
    assert diagnostics.completion_status == "interrupted"
    assert diagnostics.generated_token_count == 512


def test_financial_analysis_narrative_uses_bounded_output_policy(monkeypatch):
    captured = {}

    class FakeClient:
        def chat_completion(self, **kwargs):
            captured.update(kwargs)
            return iter([_chunk("Concise."), _chunk(finish_reason="stop")])

    monkeypatch.setattr(llm_service.settings, "E2E_TEST_MODE", False)
    monkeypatch.setattr(llm_service, "_client", FakeClient())

    content, diagnostics = _drain(
        llm_service.stream_answer(
            ["DETERMINISTIC FINANCIAL ANALYSIS EVIDENCE"],
            "Compare company revenue.",
            bounded_financial_analysis=True,
        )
    )

    assert content == "Concise."
    assert llm_service.FINANCIAL_ANALYSIS_OUTPUT_TOKEN_LIMIT == 512
    assert captured["max_tokens"] == llm_service.FINANCIAL_ANALYSIS_OUTPUT_TOKEN_LIMIT
    assert diagnostics.output_token_limit == llm_service.FINANCIAL_ANALYSIS_OUTPUT_TOKEN_LIMIT
    prompt = "\n".join(message["content"] for message in captured["messages"])
    assert "Return plain-text bullets only" in prompt
    assert "Never use Markdown tables" in prompt
    assert "Keep the complete narrative within 150 words" in prompt
    assert "Prefer this compact shape" not in prompt
