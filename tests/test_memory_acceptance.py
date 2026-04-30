"""Tests for typed memory acceptance and tag stripping."""

from shared.memory.acceptance import evaluate_memory_candidate
from shared.memory.streaming_tags import strip_save_memory_blocks, parse_save_memory_attributes


def test_accepts_profile_fact():
    r = evaluate_memory_candidate("User is a patent attorney in London.", memory_type="profile_fact")
    assert r.accepted
    assert "patent attorney" in r.content.lower()


def test_rejects_empty():
    r = evaluate_memory_candidate("   ")
    assert not r.accepted


def test_rejects_sensitive_api_key_phrase():
    r = evaluate_memory_candidate("my api key is sk-test1234567890abcdef")
    assert not r.accepted


def test_parse_save_memory_attributes():
    t, s = parse_save_memory_attributes(' type="preference" scope="global" ')
    assert t == "preference"
    assert s == "global"


def test_strip_save_memory_blocks():
    text = 'Hello <save_memory type="preference" scope="global">Prefers concise.</save_memory> world.'
    assert "Hello" in strip_save_memory_blocks(text)
    assert "save_memory" not in strip_save_memory_blocks(text)
    assert "Prefers concise" not in strip_save_memory_blocks(text)


def test_prepare_user_memories_for_model_filters_conversation_scope():
    from shared.memory.prompt_format import prepare_user_memories_for_model

    raw = [
        {"content": "Global fact", "type": "profile_fact", "scope": "global"},
        {
            "content": "Thread only",
            "type": "issue_summary",
            "scope": "conversation",
            "conversation_id": "abc",
        },
    ]
    lines = prepare_user_memories_for_model(raw, "abc")
    assert any("Global fact" in L for L in lines)
    assert any("Thread only" in L for L in lines)

    lines_other = prepare_user_memories_for_model(raw, "xyz")
    assert any("Global fact" in L for L in lines_other)
    assert not any("Thread only" in L for L in lines_other)
