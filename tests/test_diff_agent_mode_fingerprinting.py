from diff_agent_mode import normalize_paragraph_map, validate_paragraph_map_hashes
from shared.utils.fingerprint import compute_paragraph_hash


def test_normalize_paragraph_map_supports_string_and_object_formats():
    raw_map = {
        "para-0": "Alpha text",
        "para-1": {"text": "Beta text", "hash": "abcd1234abcd1234"},
    }

    text_map, hash_map = normalize_paragraph_map(raw_map)

    assert text_map["para-0"] == "Alpha text"
    assert text_map["para-1"] == "Beta text"
    assert hash_map["para-1"] == "abcd1234abcd1234"
    assert "para-0" not in hash_map


def test_validate_paragraph_map_hashes_uses_payload_hashes_when_base_state_missing():
    text_map = {"para-0": "Hello world"}
    expected_hash = compute_paragraph_hash("Hello world")
    hash_map = {"para-0": expected_hash}

    result = validate_paragraph_map_hashes(
        paragraph_text_map=text_map,
        paragraph_hash_map=hash_map,
        base_state=None,
    )

    assert result["all_valid"] is True
    assert result["mismatched_paragraphs"] == []
    assert result["details"][0]["hash_match"] is True


def test_validate_paragraph_map_hashes_prefers_base_state_hashes():
    text_map = {"para-0": "Current text"}
    payload_hash_map = {"para-0": compute_paragraph_hash("Current text")}
    base_state = {
        "paragraphs": [
            {"id": "para-0", "hash": compute_paragraph_hash("Different original text")}
        ]
    }

    result = validate_paragraph_map_hashes(
        paragraph_text_map=text_map,
        paragraph_hash_map=payload_hash_map,
        base_state=base_state,
    )

    assert result["all_valid"] is False
    assert result["mismatched_paragraphs"] == ["para-0"]
    assert result["details"][0]["expected_hash"] == compute_paragraph_hash("Different original text")


def test_validate_paragraph_map_hashes_marks_paragraph_valid_when_no_expected_hash():
    text_map = {"para-99": "No baseline hash available"}
    hash_map = {}

    result = validate_paragraph_map_hashes(
        paragraph_text_map=text_map,
        paragraph_hash_map=hash_map,
        base_state=None,
    )

    assert result["all_valid"] is True
    assert result["details"][0]["paragraph_id"] == "para-99"
    assert result["details"][0]["hash_match"] is True
