from src.api import chat_stream


def test_old_model_is_a_chat_choice_without_changing_default():
    public = chat_stream.capabilities()["models"]
    ids = [entry["id"] for entry in public]

    assert "old" in ids
    assert next(entry["label"] for entry in public if entry["id"] == "old") == "Old-Model"
    assert chat_stream.DEFAULT_MODEL_ID == "vtea"
    assert chat_stream.CHAT_MODEL_BY_ID["old"].alias == "chat-old"
    assert not chat_stream.CHAT_MODEL_BY_ID["old"].is_fallback_route
