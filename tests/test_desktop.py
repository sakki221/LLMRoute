from llmroute import desktop


def test_first_run_writes_starter_config_and_loads(tmp_path):
    cfg, path = desktop._load(tmp_path)
    assert path.read_text().startswith("# LLMRoute settings")
    assert cfg.models == []  # the starter file declares nothing
    assert cfg.log.path == str(tmp_path / "decisions.db")


def test_port_helpers():
    p = desktop._free_port("127.0.0.1")
    assert desktop._port_free("127.0.0.1", p)
    assert not desktop._is_llmroute(f"http://127.0.0.1:{p}")
