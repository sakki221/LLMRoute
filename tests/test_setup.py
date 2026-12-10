import httpx

from llmroute import cli
from llmroute.config import Config, HostedModelCfg, load_config, load_dotenv
from llmroute.registry import Registry


def test_free_providers_are_built_in():
    cfg = Config()
    assert cfg.provider("groq").base_url == "https://api.groq.com/openai/v1"
    assert cfg.provider("groq").api_key_env == "GROQ_API_KEY"
    assert cfg.provider("gemini").api_key_env == "GEMINI_API_KEY"
    assert cfg.provider("gemini").base_url.endswith("/v1beta/openai")


def test_openrouter_model_ids_keep_their_slash():
    cfg = Config(models=[HostedModelCfg(id="openrouter/meta-llama/llama-3.3-70b-instruct:free")])
    reg = Registry(cfg, httpx.AsyncClient())
    m = reg._hosted["openrouter/meta-llama/llama-3.3-70b-instruct:free"]
    assert m.name == "meta-llama/llama-3.3-70b-instruct:free"
    assert m.api_key_env == "OPENROUTER_API_KEY"


def test_dotenv_loads_without_overriding(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    env = tmp_path / ".env"
    env.write_text(
        '# my keys\nGROQ_API_KEY="gsk_test"\nexport GEMINI_API_KEY=from-file\n\nBROKEN LINE\n',
        encoding="utf-8",
    )
    loaded = load_dotenv(env)
    import os

    assert loaded == ["GROQ_API_KEY"]
    assert os.environ["GROQ_API_KEY"] == "gsk_test"
    assert os.environ["GEMINI_API_KEY"] == "from-env"
    monkeypatch.delenv("GROQ_API_KEY")


def test_config_folder_dotenv_is_read(tmp_path, monkeypatch):
    monkeypatch.delenv("LLMROUTE_TEST_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "conf"
    folder.mkdir()
    (folder / "router.yaml").write_text("prefer: cheapest\n", encoding="utf-8")
    (folder / ".env").write_text("LLMROUTE_TEST_KEY=abc\n", encoding="utf-8")
    cfg = load_config(folder / "router.yaml")
    import os

    assert cfg.prefer == "cheapest"
    assert os.environ["LLMROUTE_TEST_KEY"] == "abc"
    monkeypatch.delenv("LLMROUTE_TEST_KEY")


def test_keys_command_never_prints_the_key(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_value")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert cli.main(["keys"]) == 0
    out = capsys.readouterr().out
    assert "gsk_secret_value" not in out
    assert "groq" in out and "set" in out
    assert "missing" in out


def test_remote_models_needs_a_key(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert cli.main(["remote-models", "groq"]) == 2
    assert "GROQ_API_KEY is not set" in capsys.readouterr().out


def test_free_example_config_loads():
    from pathlib import Path

    path = Path(__file__).parent.parent / "examples" / "router.free.yaml"
    cfg = load_config(path)
    reg = Registry(cfg, httpx.AsyncClient())
    assert {m.split("/")[0] for m in reg._hosted} == {"groq", "gemini", "openrouter"}
    assert all(m.cost_in == 0 and m.cost_out == 0 for m in reg._hosted.values())
