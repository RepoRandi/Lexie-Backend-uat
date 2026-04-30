"""
Manual Testing Script untuk Paragraph Fingerprinting

Jalankan dengan:
    python test_fingerprint_manual.py

Prerequisites:
    pip install requests

Note: Backend harus sudah jalan di localhost:8000
"""

import requests
import json
import hashlib
import time

BASE_URL = "http://localhost:8000"

# ============================================
# HELPER FUNCTIONS
# ============================================

def normalize_for_hash(text: str) -> str:
    """Normalize text for hashing (same as backend)."""
    import re
    import unicodedata
    if not isinstance(text, str):
        text = str(text)
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip().lower()
    return text

def compute_hash(text: str) -> str:
    """Compute paragraph hash (same as backend)."""
    normalized = normalize_for_hash(text)
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()[:16]

def print_response(title: str, response: dict):
    """Pretty print response."""
    print(f"\n{'='*60}")
    print(f"📋 {title}")
    print('='*60)
    print(json.dumps(response, indent=2, ensure_ascii=False))

# ============================================
# TEST SCENARIOS
# ============================================

def test_1_basic_fingerprinting():
    """Test basic fingerprinting dengan /edit-lexie"""
    print("\n" + "🧪 TEST 1: Basic Fingerprinting".center(60, "="))
    
    # Simulasi dokumen dengan 3 paragraf
    paragraphs = {
        "para-0": "This is the introduction paragraph.",
        "para-1": "This is the main content paragraph.",
        "para-2": "This is the conclusion paragraph."
    }
    
    # Build paragraph_map dengan hash
    paragraph_map = {}
    for para_id, text in paragraphs.items():
        paragraph_map[para_id] = {
            "text": text,
            "hash": compute_hash(text)
        }
    
    print("\n📝 Paragraph Map yang dikirim:")
    for para_id, data in paragraph_map.items():
        print(f"  {para_id}: hash={data['hash'][:8]}... text='{data['text'][:30]}...'")
    
    # Request ke /edit-lexie
    # NOTE: Ini akan fail kalau tidak ada API key, tapi struktur request benar
    request_data = {
        "prompt": "Make this more professional",
        "document_content": "\n\n".join(paragraphs.values()),
        "enable_fingerprinting": True,
        "paragraph_map": paragraph_map,
        "doc_version": 1
    }
    
    print("\n📤 Request ke /edit-lexie:")
    print(f"  enable_fingerprinting: True")
    print(f"  doc_version: 1")
    print(f"  paragraphs: {len(paragraph_map)}")
    
    try:
        response = requests.post(
            f"{BASE_URL}/edit-lexie",
            json=request_data,
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            print_response("Response dari /edit-lexie", data)
            
            if "base_state" in data:
                print("\n✅ Fingerprinting BERHASIL!")
                print(f"  suggestion_id: {data.get('suggestion_id', 'N/A')}")
                print(f"  base_state expires: {data['base_state'].get('expires_at', 'N/A')}")
                return data
            else:
                print("\n⚠️ Response tidak mengandung base_state")
        else:
            print(f"\n❌ Error {response.status_code}: {response.text[:200]}")
            
    except requests.exceptions.ConnectionError:
        print("\n❌ Backend tidak berjalan! Jalankan: python main.py")
    except Exception as e:
        print(f"\n❌ Error: {e}")
    
    return None


def test_2_validate_no_conflict():
    """Test validation ketika dokumen TIDAK berubah"""
    print("\n" + "🧪 TEST 2: Validate - No Conflict".center(60, "="))
    
    # Simulasi base_state (seolah-olah dari /edit-lexie sebelumnya)
    original_text = "This is the introduction paragraph."
    
    base_state = {
        "suggestion_id": "test-suggestion-001",
        "doc_version": 1,
        "paragraph_hashes": {
            "para-0": compute_hash(original_text)
        },
        "document_fingerprint": compute_hash(original_text),
        "created_at": "2026-04-04T04:00:00Z",
        "expires_at": "2026-04-04T04:30:00Z"
    }
    
    # Current paragraphs SAMA dengan original (no change)
    current_paragraphs = {
        "para-0": {
            "text": original_text,  # Sama!
            "hash": compute_hash(original_text)
        }
    }
    
    request_data = {
        "suggestion_id": "test-suggestion-001",
        "base_state": base_state,
        "current_paragraphs": current_paragraphs
    }
    
    print("\n📤 Request ke /validate-suggestion:")
    print(f"  Original: '{original_text[:40]}...'")
    print(f"  Current:  '{original_text[:40]}...'")
    print(f"  Expected: NO CONFLICT")
    
    try:
        response = requests.post(
            f"{BASE_URL}/validate-suggestion",
            json=request_data,
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            print_response("Validation Response", data)
            
            if data.get("valid"):
                print("\n✅ TEST PASSED: No conflict detected (as expected)")
            else:
                print("\n❌ TEST FAILED: Unexpected conflict")
        else:
            print(f"\n❌ Error {response.status_code}: {response.text[:200]}")
            
    except requests.exceptions.ConnectionError:
        print("\n❌ Backend tidak berjalan!")
    except Exception as e:
        print(f"\n❌ Error: {e}")


def test_3_validate_minor_edit():
    """Test validation ketika ada MINOR edit"""
    print("\n" + "🧪 TEST 3: Validate - Minor Edit".center(60, "="))
    
    original_text = "This is the introduction paragraph with some content."
    modified_text = "This is the introduction paragraph with some contentt."  # Typo: extra 't'
    
    base_state = {
        "suggestion_id": "test-suggestion-002",
        "doc_version": 1,
        "paragraph_hashes": {
            "para-0": compute_hash(original_text)
        },
        "document_fingerprint": compute_hash(original_text),
        "created_at": "2026-04-04T04:00:00Z",
        "expires_at": "2026-04-04T04:30:00Z"
    }
    
    current_paragraphs = {
        "para-0": {
            "text": modified_text,  # Slight change!
            "hash": compute_hash(modified_text)
        }
    }
    
    request_data = {
        "suggestion_id": "test-suggestion-002",
        "base_state": base_state,
        "current_paragraphs": current_paragraphs
    }
    
    print("\n📤 Request ke /validate-suggestion:")
    print(f"  Original: '{original_text}'")
    print(f"  Current:  '{modified_text}'")
    print(f"  Expected: MINOR_EDIT conflict")
    
    try:
        response = requests.post(
            f"{BASE_URL}/validate-suggestion",
            json=request_data,
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            print_response("Validation Response", data)
            
            conflicts = data.get("conflicts", [])
            if conflicts and conflicts[0].get("conflict_type") == "minor_edit":
                print("\n✅ TEST PASSED: Minor edit detected correctly")
            elif not conflicts or data.get("valid"):
                print("\n⚠️ Minor edit was auto-resolved (still valid)")
        else:
            print(f"\n❌ Error {response.status_code}: {response.text[:200]}")
            
    except requests.exceptions.ConnectionError:
        print("\n❌ Backend tidak berjalan!")
    except Exception as e:
        print(f"\n❌ Error: {e}")


def test_4_validate_major_edit():
    """Test validation ketika ada MAJOR edit"""
    print("\n" + "🧪 TEST 4: Validate - Major Edit".center(60, "="))
    
    original_text = "This is the introduction paragraph."
    modified_text = "Completely rewritten introduction with different content entirely!"
    
    base_state = {
        "suggestion_id": "test-suggestion-003",
        "doc_version": 1,
        "paragraph_hashes": {
            "para-0": compute_hash(original_text)
        },
        "document_fingerprint": compute_hash(original_text),
        "created_at": "2026-04-04T04:00:00Z",
        "expires_at": "2026-04-04T04:30:00Z"
    }
    
    current_paragraphs = {
        "para-0": {
            "text": modified_text,  # Major change!
            "hash": compute_hash(modified_text)
        }
    }
    
    request_data = {
        "suggestion_id": "test-suggestion-003",
        "base_state": base_state,
        "current_paragraphs": current_paragraphs
    }
    
    print("\n📤 Request ke /validate-suggestion:")
    print(f"  Original: '{original_text}'")
    print(f"  Current:  '{modified_text}'")
    print(f"  Expected: MAJOR_EDIT or CONTENT_REPLACED conflict")
    
    try:
        response = requests.post(
            f"{BASE_URL}/validate-suggestion",
            json=request_data,
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            print_response("Validation Response", data)
            
            conflicts = data.get("conflicts", [])
            if conflicts:
                conflict_type = conflicts[0].get("conflict_type")
                if conflict_type in ["major_edit", "content_replaced"]:
                    print(f"\n✅ TEST PASSED: {conflict_type} detected correctly")
                else:
                    print(f"\n⚠️ Unexpected conflict type: {conflict_type}")
            else:
                print("\n❌ TEST FAILED: No conflict detected")
        else:
            print(f"\n❌ Error {response.status_code}: {response.text[:200]}")
            
    except requests.exceptions.ConnectionError:
        print("\n❌ Backend tidak berjalan!")
    except Exception as e:
        print(f"\n❌ Error: {e}")


def test_5_validate_deleted():
    """Test validation ketika paragraf di-DELETE"""
    print("\n" + "🧪 TEST 5: Validate - Paragraph Deleted".center(60, "="))
    
    original_text = "This paragraph will be deleted."
    
    base_state = {
        "suggestion_id": "test-suggestion-004",
        "doc_version": 1,
        "paragraph_hashes": {
            "para-0": compute_hash(original_text)
        },
        "document_fingerprint": compute_hash(original_text),
        "created_at": "2026-04-04T04:00:00Z",
        "expires_at": "2026-04-04T04:30:00Z"
    }
    
    # Empty current paragraphs = deleted!
    current_paragraphs = {}
    
    request_data = {
        "suggestion_id": "test-suggestion-004",
        "base_state": base_state,
        "current_paragraphs": current_paragraphs
    }
    
    print("\n📤 Request ke /validate-suggestion:")
    print(f"  Original: '{original_text}'")
    print(f"  Current:  (DELETED)")
    print(f"  Expected: DELETED conflict")
    
    try:
        response = requests.post(
            f"{BASE_URL}/validate-suggestion",
            json=request_data,
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            print_response("Validation Response", data)
            
            conflicts = data.get("conflicts", [])
            if conflicts and conflicts[0].get("conflict_type") == "deleted":
                print("\n✅ TEST PASSED: Deleted paragraph detected correctly")
            else:
                print("\n❌ TEST FAILED: Expected 'deleted' conflict")
        else:
            print(f"\n❌ Error {response.status_code}: {response.text[:200]}")
            
    except requests.exceptions.ConnectionError:
        print("\n❌ Backend tidak berjalan!")
    except Exception as e:
        print(f"\n❌ Error: {e}")


def test_hash_consistency():
    """Test apakah hash computation consistent dengan backend"""
    print("\n" + "🧪 TEST 0: Hash Consistency Check".center(60, "="))
    
    test_strings = [
        "Hello World",
        "  Hello   World  ",  # Extra whitespace
        "HELLO WORLD",        # Uppercase
        "hello world",        # Lowercase
    ]
    
    print("\nComputed hashes (should all be SAME for normalized text):")
    hashes = []
    for s in test_strings:
        h = compute_hash(s)
        hashes.append(h)
        print(f"  '{s}' → {h}")
    
    if len(set(hashes)) == 1:
        print("\n✅ All hashes MATCH - normalization working correctly")
    else:
        print("\n❌ Hashes DON'T match - normalization issue!")


# ============================================
# MAIN
# ============================================

def main():
    print("\n")
    print("╔════════════════════════════════════════════════════════════╗")
    print("║     PARAGRAPH FINGERPRINTING - MANUAL TEST SCRIPT          ║")
    print("╚════════════════════════════════════════════════════════════╝")
    
    print("\n⚠️  Pastikan backend sudah jalan: python main.py")
    print("    Backend URL: http://localhost:8000")
    
    input("\nTekan ENTER untuk mulai test...")
    
    # Run tests
    test_hash_consistency()
    
    # Test 1 membutuhkan API key yang valid, jadi mungkin akan fail
    # test_1_basic_fingerprinting()
    
    # Test 2-5 bisa jalan tanpa API key (hanya test validation)
    test_2_validate_no_conflict()
    test_3_validate_minor_edit()
    test_4_validate_major_edit()
    test_5_validate_deleted()
    
    print("\n")
    print("═" * 60)
    print("✅ All tests completed!")
    print("═" * 60)
    print("\nNote: Test 1 (edit-lexie) membutuhkan API key yang valid.")
    print("      Test 2-5 menguji /validate-suggestion endpoint.")


if __name__ == "__main__":
    main()
