import json
from types import SimpleNamespace

import pytest

from pink.judge import JudgeConfig, extract_scores, grade, judge_from_preset, parse_judge_response
from pink.rubric import RUBRIC_ITEMS, SCORE_COLUMNS, canonical_item

GOOD = {"scores": [{"item": i, "score": s, "justification": "ok"} for i, s in zip(RUBRIC_ITEMS, [20, 15, 10, 5, 0])],
        "total": 50}


def test_parse_plain_fenced_and_thinking():
    assert parse_judge_response(json.dumps(GOOD))["total"] == 50
    assert parse_judge_response("```json\n" + json.dumps(GOOD) + "\n```")["total"] == 50
    noisy = "Let me think {draft}... </think>\nHere you go: " + json.dumps(GOOD) + " done"
    assert parse_judge_response(noisy)["total"] == 50
    assert parse_judge_response("<think>{\"scores\": []}</think>" + json.dumps(GOOD))["total"] == 50


def test_parse_trailing_commas():
    text = json.dumps(GOOD)[:-1] + ",}"
    assert parse_judge_response("Result: " + text)["total"] == 50


def test_parse_unescaped_latex():
    # Small judges (e.g. Qwen3.5-9B without thinking) copy LaTeX into the justification without escaping it.
    raw = ('{"scores": [{"item": "Core Formula/Principle Identification", "score": 20, '
           '"justification": "uses \\( P(n,n) \\), \\{1,2,3\\} and r^3 = 8 \\implies r = 2, $6 \\cdot 2^2$"}], "total": 20}')
    with pytest.raises(json.JSONDecodeError):
        json.loads(raw)
    parsed = parse_judge_response("```json\n" + raw + "\n```")
    assert parsed["total"] == 20
    assert parsed["scores"][0]["justification"].startswith("uses \\( P(n,n) \\)")


def test_parse_missing_brace_and_raw_newline():
    # Granite-4.2-8B often drops the "}" after the last item; some judges put raw newlines inside strings.
    items = [f'{{"item": "{i}", "score": {s}, "justification": "ok"}}' for i, s in zip(RUBRIC_ITEMS, [20, 15, 10, 5, 0])]
    broken = '{"scores": [' + ", ".join(items)[:-1] + '\n  ],\n  "total": 50\n}'
    with pytest.raises(json.JSONDecodeError):
        json.loads(broken)
    scores, _ = extract_scores(parse_judge_response(broken))
    assert [scores[i] for i in RUBRIC_ITEMS] == [20, 15, 10, 5, 0]
    raw_newline = json.dumps(GOOD).replace('"ok"', '"line one\nline two"', 1)
    assert parse_judge_response(raw_newline)["total"] == 50


def test_regex_fallback_needs_all_items():
    partial = '{"scores": [{"item": "%s", "score": 20, "justification": "x"' % RUBRIC_ITEMS[0]
    with pytest.raises(ValueError):
        parse_judge_response(partial)


def test_light_judge_preset_keeps_thinking_on():
    cfg = judge_from_preset("qwen3.5-9b")
    assert cfg.model == "Qwen/Qwen3.5-9B"
    assert cfg.extra_body["chat_template_kwargs"]["enable_thinking"] is True
    assert (cfg.temperature, cfg.top_p, cfg.extra_body["top_k"]) == (1.0, 0.95, 20)
    assert cfg.timeout >= 3600


def test_parse_valid_escapes_untouched():
    text = json.dumps({**GOOD, "note": 'already escaped \\( x \\), a quote " and é'})
    assert parse_judge_response(text)["note"] == 'already escaped \\( x \\), a quote " and é'


def test_parse_failure():
    with pytest.raises(ValueError):
        parse_judge_response("no json here")


def test_extract_scores_clamps_and_matches_names():
    data = {"scores": [
        {"item": "core formula / principle identification", "score": "18/20", "justification": ""},
        {"item": "Condition/Boundary Application", "score": 25, "justification": ""},
        {"item": "Calculation Accuracy (Early-Mid)", "score": -3, "justification": ""},
        {"item": "Calculation Accuracy (Late)", "score": 12.6, "justification": ""},
        {"item": "Final Value Verification", "score": 7, "justification": ""},
    ]}
    scores, _ = extract_scores(data)
    assert [scores[i] for i in RUBRIC_ITEMS] == [18, 20, 0, 13, 7]


def test_extract_scores_positional_fallback_and_missing():
    data = {"scores": [{"item": f"x{k}", "score": k} for k in range(5)]}
    scores, _ = extract_scores(data)
    assert [scores[i] for i in RUBRIC_ITEMS] == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        extract_scores({"scores": GOOD["scores"][:4]})


def test_ambiguous_item_name_is_not_guessed():
    assert canonical_item("Calculation Accuracy") is None
    assert canonical_item("Final Value") == "Final Value Verification"


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


def test_grade_retries_then_succeeds():
    client = FakeClient(["garbage", json.dumps(GOOD)])
    cfg = JudgeConfig(model="m", base_url="http://x/v1", max_attempts=3)
    row = grade(client, cfg, "P", "S", "id1")
    assert row["success"] and row["attempts"] == 2 and row["total_score"] == 50
    assert [row[c] for c in SCORE_COLUMNS] == [20, 15, 10, 5, 0]
    msgs = client.calls[0]["messages"]
    assert msgs[0]["role"] == "system" and "**Student Solution:**\nS" in msgs[1]["content"]


def test_grade_records_failure_and_empty_solution():
    cfg = JudgeConfig(model="m", base_url="http://x/v1", max_attempts=1)
    row = grade(FakeClient([RuntimeError("boom")]), cfg, "P", "S", "id1")
    assert not row["success"] and "boom" in row["error"]
    assert grade(FakeClient([]), cfg, "P", "   ", "id2")["error"] == "empty solution"


def test_request_parameters_per_backend():
    client = FakeClient([json.dumps(GOOD)])
    grade(client, judge_from_preset("gpt-5", max_tokens=100), "P", "S")
    kw = client.calls[0]
    assert kw["model"] == "gpt-5-2025-08-07" and kw["reasoning_effort"] == "medium"
    assert kw["max_completion_tokens"] == 100 and "temperature" not in kw

    client = FakeClient([json.dumps(GOOD)])
    grade(client, judge_from_preset("qwen3-next-80b"), "P", "S")
    kw = client.calls[0]
    assert kw["temperature"] == 0.6 and kw["top_p"] == 0.95 and "max_tokens" not in kw


def test_truncated_response_gets_actionable_error():
    client = FakeClient([])
    truncated = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length",
                                                         message=SimpleNamespace(content="Okay, let's think..."))])
    client.chat.completions.create = lambda **kw: truncated
    row = grade(client, JudgeConfig(model="m", base_url="http://x/v1", max_attempts=1), "P", "S")
    assert not row["success"] and "finish_reason=length" in row["error"] and "max-model-len" in row["error"]


class _HTTPError(Exception):
    """Stands in for openai.APIStatusError (``status_code``, ``code`` and the server's message)."""

    def __init__(self, message, status_code=400, code=None):
        super().__init__(message)
        self.status_code, self.code = status_code, code


def test_too_long_request_is_not_retried():
    vllm = _HTTPError("Error code: 400 - This model's maximum context length is 16384 tokens. However, you "
                      "requested 21000 tokens (21000 in the messages, 0 in the completion).")
    client = FakeClient([vllm, json.dumps(GOOD)])
    row = grade(client, JudgeConfig(model="m", base_url="http://x/v1", max_attempts=5), "P", "loop " * 9000)
    assert not row["success"] and row["error"].startswith("too_long:") and "maximum context length" in row["error"]
    assert row["attempts"] == 1 and len(client.calls) == 1

    openai_style = _HTTPError("Error code: 400 - {'error': {'message': '...'}}", code="context_length_exceeded")
    row = grade(FakeClient([openai_style]), JudgeConfig(model="m", max_attempts=5), "P", "S")
    assert row["error"].startswith("too_long:") and row["attempts"] == 1


def test_other_http_errors_are_still_retried():
    client = FakeClient([_HTTPError("Error code: 503 - maximum context length", status_code=503), json.dumps(GOOD)])
    row = grade(client, JudgeConfig(model="m", base_url="http://x/v1", max_attempts=2), "P", "S")
    assert row["success"] and row["attempts"] == 2


def test_presets_use_their_paper_instructions():
    from pink.rubric import GPT5_PAPER_INSTRUCTIONS, GRADING_INSTRUCTIONS

    gpt5 = judge_from_preset("gpt-5")
    assert gpt5.instructions == GPT5_PAPER_INSTRUCTIONS and "Grading Guidelines" not in GPT5_PAPER_INSTRUCTIONS
    assert "## Rubric" in GPT5_PAPER_INSTRUCTIONS and "## Output Format" in GPT5_PAPER_INSTRUCTIONS
    assert judge_from_preset("qwen3-next-80b").instructions == GRADING_INSTRUCTIONS
    client = FakeClient([json.dumps(GOOD)])
    grade(client, gpt5, "P", "S")
    assert client.calls[0]["messages"][0]["content"] == GPT5_PAPER_INSTRUCTIONS


def test_closest_judge_preset():
    cfg = judge_from_preset("qwen3.8-27b")
    assert cfg.model == "Qwen/Qwen3.8-27B"
    assert cfg.extra_body["chat_template_kwargs"]["enable_thinking"] is True
    assert (cfg.temperature, cfg.top_p, cfg.extra_body["top_k"]) == (1.0, 0.95, 20)
