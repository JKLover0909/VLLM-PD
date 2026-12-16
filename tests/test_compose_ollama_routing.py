"""Dev and Production now run on separate hosts, each owning its own bridge."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
OLLAMA_BASE = "http://host.docker.internal:11435"


def _services(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return yaml.safe_load(f)["services"]


@pytest.mark.parametrize("compose", ["docker-compose.web.yml", "docker-compose.dev.yml"])
def test_litellm_can_reach_host_ollama(compose):
    litellm = _services(compose)["litellm"]
    expected = "http://172.17.0.1:11435" if compose == "docker-compose.dev.yml" else OLLAMA_BASE
    assert litellm["environment"]["OLLAMA_API_BASE"] == expected
    assert "host.docker.internal:host-gateway" in litellm["extra_hosts"]


@pytest.mark.parametrize("compose", ["docker-compose.web.yml", "docker-compose.dev.yml"])
def test_each_host_runs_its_own_bridge(compose):
    services = _services(compose)
    proxy = services["ollama-proxy"]
    assert proxy["network_mode"] == "host"
    assert "TCP-LISTEN:11435,bind=172.17.0.1,fork,reuseaddr" in proxy["command"]
    assert "TCP:127.0.0.1:11434" in proxy["command"]
    assert "ollama-proxy" in services["litellm"]["depends_on"]


def test_dev_mms_credentials_inherited_from_service_env_file():
    app = _services("docker-compose.dev.yml")["app"]
    assert app["env_file"]
    assert not {"MMS_VIEW_API_URL", "MMS_VIEW_API_KEY"}.intersection(app["environment"])
