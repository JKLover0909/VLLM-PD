from collections import defaultdict
from pathlib import Path

import yaml


CONFIG_PATH = Path(__file__).resolve().parents[1] / "litellm_config.yaml"
REMOTE_MODEL = "os.environ/REMOTE_LLM_MODEL"
CHAT_ALIASES = ("auto-model", "local-qwen-chat")
CODER_ALIASES = ("local-qwen-coder", "coding-model")
# General Chat surface (/chat/stream): one alias per selectable LAN model. The
# upstream names are literals that must equal the public labels in config.py.
CHAT_SURFACE_MODELS = {
    "chat-vtea": "vtea-1.2",
    "chat-hingon": "Hingon 0.1 Free",
    "chat-old": "ollama_chat/gemma4:12b",
}
LOCAL_ONLY_ALIASES = tuple(CHAT_SURFACE_MODELS)
ALL_ALIASES = CHAT_ALIASES + CODER_ALIASES
REMOTE_KEY_REFS = {
    "os.environ/REMOTE_LLM_API_KEY",
    "os.environ/REMOTE_LLM_API_KEY_2",
}
AZURE_MODEL = "openai/gpt-5.4-mini"
CLOUD_MODELS = {
    "azure-chat-fallback",
    "azure-coder-fallback",
}
ROLE_FALLBACKS = {
    "auto-model": ["azure-chat-fallback"],
    "local-qwen-chat": ["azure-chat-fallback"],
    "local-qwen-coder": ["azure-coder-fallback"],
    "coding-model": ["azure-coder-fallback"],
}


def _load_config():
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def _deployments_by_name(config):
    grouped = defaultdict(list)
    for model in config["model_list"]:
        grouped[model["model_name"]].append(model)
    return grouped


def _fallbacks_by_name(config):
    return {
        model_name: fallback_names
        for fallback in config["router_settings"]["fallbacks"]
        for model_name, fallback_names in fallback.items()
    }


def test_every_alias_uses_shared_remote_primary_with_both_key_slots():
    grouped = _deployments_by_name(_load_config())
    for name in ALL_ALIASES:
        deployments = grouped[name]
        assert len(deployments) == 2
        keys = set()
        for entry in deployments:
            params = entry["litellm_params"]
            assert params["model"] == REMOTE_MODEL
            assert params["custom_llm_provider"] == "openai"
            assert params["api_base"] == "os.environ/REMOTE_LLM_API_BASE"
            assert params["allowed_openai_params"] == ["reasoning_effort"]
            assert params["reasoning_effort"] == "none"
            assert "think" not in params
            assert "extra_body" not in params
            assert entry["model_info"]["max_input_tokens"] == 8192
            keys.add(params["api_key"])
        assert keys == REMOTE_KEY_REFS


def test_chat_surface_aliases_use_selectable_models():
    from src.api import chat_stream
    from src.api.config import (
        CHAT_MODEL_HINGON_NAME,
        CHAT_MODEL_OLD_NAME,
        CHAT_MODEL_VTEA_NAME,
    )

    assert CHAT_SURFACE_MODELS == {
        "chat-vtea": CHAT_MODEL_VTEA_NAME,
        "chat-hingon": CHAT_MODEL_HINGON_NAME,
        "chat-old": "ollama_chat/gemma4:12b",
    }
    assert CHAT_MODEL_OLD_NAME == "Old-Model"
    assert {
        model.alias
        for model in chat_stream.CHAT_MODELS
        if not model.is_fallback_route
    } == set(CHAT_SURFACE_MODELS)

    grouped = _deployments_by_name(_load_config())
    for alias, model in CHAT_SURFACE_MODELS.items():
        deployments = grouped[alias]
        if alias == "chat-old":
            assert len(deployments) == 1
            params = deployments[0]["litellm_params"]
            assert params["model"] == "ollama_chat/gemma4:12b"
            assert params["api_base"] == "os.environ/OLLAMA_API_BASE"
            assert "api_key" not in params
            assert grouped[alias][0]["model_info"]["max_input_tokens"] == 16384
            continue
        assert len(deployments) == 2
        deployment_keys = {
            d["litellm_params"]["api_key"] for d in deployments
        }
        assert deployment_keys == REMOTE_KEY_REFS
        for entry in deployments:
            params = entry["litellm_params"]
            assert params["model"] == model
            assert params["api_base"] == "os.environ/REMOTE_LLM_API_BASE"
            assert params["custom_llm_provider"] == "openai"
            assert params["reasoning_effort"] == "none"
    assert "general-chat" not in grouped


def test_no_literal_remote_endpoint_or_secret_in_config():
    config_text = CONFIG_PATH.read_text(encoding="utf-8")
    assert "192.168.10.116" not in config_text
    assert "192.84.106.81" not in config_text
    assert "http://" not in config_text
    assert "sk-" not in config_text
    assert "REMOTE_LLM_API_BASE" in config_text
    assert "REMOTE_LLM_MODEL" in config_text


def test_config_has_no_legacy_or_hardware_llm_routes():
    config_text = CONFIG_PATH.read_text(encoding="utf-8")
    grouped = _deployments_by_name(_load_config())

    assert "CHAT_LAN_" not in config_text
    assert "swift" not in config_text.lower()
    assert "local-hardware-summary" not in grouped
    assert "local-qwen-small" not in grouped
    assert "azure-small-fallback" not in grouped
    assert "grok-model" not in grouped
    primary_models = {
        entry["litellm_params"]["model"]
        for name in ALL_ALIASES
        for entry in grouped[name]
    }
    assert primary_models == {REMOTE_MODEL}
    assert "general-chat" not in grouped


def test_azure_is_the_only_cloud_fallback_provider():
    grouped = _deployments_by_name(_load_config())

    assert CLOUD_MODELS <= grouped.keys()
    assert not any(name.startswith("openai-") for name in grouped)

    for model_name in CLOUD_MODELS:
        assert len(grouped[model_name]) == 1
        params = grouped[model_name][0]["litellm_params"]
        assert params["model"] == AZURE_MODEL
        assert params["api_key"] == "os.environ/AZURE_OPENAI_API_KEY"
        assert params["api_base"] == "os.environ/AZURE_OPENAI_ENDPOINT"
        assert "reasoning_effort" not in params


def test_fallbacks_are_sequential_role_specific_azure_only():
    config = _load_config()
    grouped = _deployments_by_name(config)
    fallbacks = _fallbacks_by_name(config)

    for model_name, expected in ROLE_FALLBACKS.items():
        assert fallbacks[model_name] == expected
        assert all(target in grouped for target in expected)

    assert "local-qwen-chat" not in fallbacks["local-qwen-coder"]
    assert "local-qwen-chat" not in fallbacks["coding-model"]


def test_chat_surface_fallback_is_at_most_the_azure_chat_fallback():
    """Remote models may use Azure; Old-Model must stay local-only.

    Chat carries attachment text and history. Keep Old-Model from routing to
    Azure and prevent other aliases from routing through the Chat surface.
    """
    config = _load_config()
    grouped = _deployments_by_name(config)
    fallbacks = _fallbacks_by_name(config)

    for name in LOCAL_ONLY_ALIASES:
        assert name in grouped
        assert fallbacks.get(name, []) in ([], ["azure-chat-fallback"])
        for entry in grouped[name]:
            expected_model = CHAT_SURFACE_MODELS[name]
            assert entry["litellm_params"]["model"] == expected_model
            if name != "chat-old":
                assert "azure" not in str(entry["litellm_params"]).lower()
    assert fallbacks.get("chat-old", []) == []
    # No other alias may route into a Chat-surface alias.
    for targets in fallbacks.values():
        assert not set(targets) & set(LOCAL_ONLY_ALIASES)


def test_fallback_graph_has_no_cycles():
    fallbacks = _fallbacks_by_name(_load_config())

    def has_cycle(node, visiting, visited):
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        for target in fallbacks.get(node, []):
            if has_cycle(target, visiting, visited):
                return True
        visiting.remove(node)
        visited.add(node)
        return False

    visited = set()
    assert not any(has_cycle(node, set(), visited) for node in fallbacks)
