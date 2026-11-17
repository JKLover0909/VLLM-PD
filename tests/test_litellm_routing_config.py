from pathlib import Path

import yaml


CONFIG_PATH = Path(__file__).resolve().parents[1] / "litellm_config.yaml"
LOCAL_MODEL = "ollama_chat/qwen3.5:9b-q8_0"
LOCAL_ALIASES = (
    "auto-model",
    "local-qwen-chat",
    "local-qwen-coder",
    "coding-model",
    "local-hardware-summary",
)
AZURE_MODEL = "openai/gpt-5.4-mini"
OPENAI_MODEL = "openai/gpt-5.4-mini"
CLOUD_MODELS = {
    "azure-chat-fallback",
    "azure-coder-fallback",
    "openai-chat-fallback",
    "openai-small-fallback",
    "openai-coder-fallback",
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


def _models_by_name(config):
    return {model["model_name"]: model for model in config["model_list"]}


def _fallbacks_by_name(config):
    return {
        model_name: fallback_names
        for fallback in config["router_settings"]["fallbacks"]
        for model_name, fallback_names in fallback.items()
    }


def test_every_local_alias_uses_the_single_host_ollama_model_without_thinking():
    models = _models_by_name(_load_config())

    for model_name in LOCAL_ALIASES:
        params = models[model_name]["litellm_params"]
        assert params["model"] == LOCAL_MODEL
        assert params["api_base"] == "os.environ/OLLAMA_API_BASE"
        assert params["think"] is False
        assert "api_key" not in params
        assert params["max_parallel_requests"] == 1
        assert models[model_name]["model_info"]["max_input_tokens"] == 8192


def test_no_alias_depends_on_the_removed_remote_swift_endpoint():
    config_text = CONFIG_PATH.read_text(encoding="utf-8")
    models = _models_by_name(_load_config())

    assert "CHAT_LAN_" not in config_text
    assert "swift" not in config_text.lower()
    local_backends = {
        model["litellm_params"]["model"]
        for model in models.values()
        if not model["litellm_params"]["model"].startswith("openai/")
    }
    assert local_backends == {LOCAL_MODEL}


def test_chat_and_helper_aliases_keep_reasoning_disabled():
    models = _models_by_name(_load_config())

    assert "local-qwen-small" not in models
    assert "azure-small-fallback" not in models
    assert "grok-model" not in models
    for model_name in ("auto-model", "local-qwen-chat"):
        params = models[model_name]["litellm_params"]
        assert params["reasoning_effort"] == "none"
        assert params["allowed_openai_params"] == ["reasoning_effort"]


def test_role_specific_cloud_aliases_do_not_reuse_openai_model_alias():
    models = _models_by_name(_load_config())

    assert CLOUD_MODELS <= models.keys()
    assert "openai-model" not in models

    for model_name in (
        "azure-chat-fallback",
        "azure-coder-fallback",
    ):
        params = models[model_name]["litellm_params"]
        assert params["model"] == AZURE_MODEL
        assert params["api_key"] == "os.environ/AZURE_OPENAI_API_KEY"
        assert params["api_base"] == "os.environ/AZURE_OPENAI_ENDPOINT"

    for model_name in (
        "openai-chat-fallback",
        "openai-small-fallback",
        "openai-coder-fallback",
    ):
        params = models[model_name]["litellm_params"]
        assert params["model"] == OPENAI_MODEL
        assert params["api_key"] == "os.environ/OPENAI_API_KEY"


def test_fallbacks_preserve_role_and_prefer_azure_before_openai():
    config = _load_config()
    models = _models_by_name(config)
    fallbacks = _fallbacks_by_name(config)

    for model_name, expected in ROLE_FALLBACKS.items():
        assert fallbacks[model_name] == expected
        assert all(target in models for target in expected)

    assert "local-qwen-chat" not in fallbacks["local-qwen-coder"]
    assert "local-qwen-chat" not in fallbacks["coding-model"]


def test_hardware_summary_alias_is_local_only_with_no_cloud_path():
    """CCTVAI host telemetry must never reach a cloud provider.

    The alias exists precisely so it can be left out of every fallback chain;
    reusing local-qwen-* would silently inherit the Azure fallback.
    """
    config = _load_config()
    models = _models_by_name(config)
    fallbacks = _fallbacks_by_name(config)

    params = models["local-hardware-summary"]["litellm_params"]
    assert params["model"] == LOCAL_MODEL
    assert params["api_base"] == "os.environ/OLLAMA_API_BASE"
    assert params["think"] is False
    assert "api_key" not in params

    # Not a fallback source: an outage errors out instead of going cloud.
    assert "local-hardware-summary" not in fallbacks
    # Not a fallback target either, so no other alias can route into it.
    for targets in fallbacks.values():
        assert "local-hardware-summary" not in targets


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
