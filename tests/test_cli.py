from retail_forecast import cli


def test_parser_has_all_commands():
    p = cli.build_parser()
    for cmd in ("etl", "validate", "eda", "train", "export-bi", "run-all", "reload-api"):
        assert p.parse_args([cmd]).command == cmd


def test_env_override(tmp_path, monkeypatch):
    from retail_forecast.config import load_config

    monkeypatch.setenv("RF__MODELS__LSTM__ENABLED", "false")
    monkeypatch.setenv("RF__INVENTORY__SERVICE_LEVEL", "0.98")
    cfg = load_config()
    assert cfg.get("models.lstm.enabled") is False and cfg.get("inventory.service_level") == 0.98
