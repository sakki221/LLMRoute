from llmroute.features import inspect_request


def req(text: str, **extra):
    return {"messages": [{"role": "user", "content": text}], **extra}


def test_short_question_is_simple():
    f = inspect_request(req("What is the capital of France?"))
    assert f.tier == "simple"
    assert not f.private


def test_code_and_multistep_is_harder():
    text = (
        "Refactor this module and explain the trade-offs.\n"
        "1. First split the class\n2. Then add tests\n```python\n"
        + "def f(x):\n    return x\n" * 80
        + "```"
    )
    f = inspect_request(req(text))
    assert f.has_code
    assert f.tier in {"medium", "complex", "reasoning"}
    assert f.tier != "simple"


def test_two_reasoning_markers_means_reasoning():
    f = inspect_request(req("Prove this step by step and analyze the edge cases."))
    assert f.tier == "reasoning"


def test_secret_is_private():
    f = inspect_request(req("my key is sk-abcdefghijklmnopqrstuvwxyz123456 please check"))
    assert f.private
    assert "api key" in f.private_reasons


def test_email_is_private_by_default_but_can_be_disabled():
    assert inspect_request(req("mail me at a.b@example.com")).private
    assert not inspect_request(req("mail me at a.b@example.com"), ["secrets"]).private


def test_images_and_tools_detected():
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            }
        ],
        "tools": [{"type": "function", "function": {"name": "x"}}],
    }
    f = inspect_request(body)
    assert f.has_images and f.has_tools
