from collections import defaultdict
from supabase import Client
import json
from shared.utils.vertexai_helper import generate_content_simple_vertexai

##############################################################################
# Email Processing: Extract specifications from email
##############################################################################


def extract_specifications_from_email(email_content):
    """
    Extracts trademark specifications and recipient information from an email.
    Returns a dictionary with the extracted information.
    """
    prompt = f"""
    You are a text analysis expert specialising in trademark applications.
    
    Extract ONLY the following:
    1. The specific products/services intended for trademark registration
    
    IMPORTANT:
    - Ignore headers, signatures, and introductory text like "I would like to register trademarks for the following items:"
    - Focus only on extracting the actual goods and services listed for registration
    - If items are in a list format, extract only the items themselves
    
    Format your response as a complete list of trademark specifications.
    
    Here's the content:
    {email_content}
    
    Return ONLY the JSON object, nothing else.
    """

    SPEC_EXTRACTION_SCHEMA = {
        "type": "object",
        "properties": {
            "specs": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of trademark goods/services extracted from the email."
            }
        },
        "required": ["specs"],
        "propertyOrdering": ["specs"],
    }
    response = _call_vertexai(prompt, response_mime_type="application/json",
        response_schema=SPEC_EXTRACTION_SCHEMA)
    response = json.loads(response)
    try:
        # Since we're asking for JSON, we'll parse it as a dictionary
        # For simplicity here, we'll just return the text and handle the parsing later
        if isinstance(response["specs"], list):
            return response["specs"]
    except Exception as e:
        print(f"Error extracting specifications: {e}")
        return {"recipient_name": "", "specifications": email_content}
    

##############################################################################
# Phase 3: LLM Handling via Vertex AI (shared backend)
##############################################################################


def _call_vertexai(prompt, temperature=0.1, max_output_tokens=8192, response_schema=None,
    response_mime_type=None):
    """Generate content using Vertex AI (shared Lexie backend)."""
    return generate_content_simple_vertexai(
        prompt,
        model=None,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        response_schema=response_schema,
        response_mime_type=response_mime_type
    )

def draft_specs_for_class_batch(class_number, specs, class_examples):
    DRAFT_SCHEMA = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "spec": {"type": "string"},
                        "class_number": {"type": "integer"},
                        "specifications": {
                            "type": "array",
                            "items": {"type": "string"}
                        }
                    },
                    "required": ["spec", "class_number", "specifications"],
                    "propertyOrdering": ["spec", "class_number", "specifications"]
                }
            }
        },
        "required": ["items"],
        "propertyOrdering": ["items"]
    }
        
    specs_block = "\n".join(f"- {spec}" for spec in specs)
    examples_block = "\n".join(f"- {example}" for example in class_examples) if class_examples else "- No examples available"

    prompt = (
        "You are an experienced trade mark registration lawyer.\n\n"
        f"Predicted NICE class: {class_number}\n\n"
        f"Example preapproved specifications from NICE class {class_number}:\n"
        f"{examples_block}\n\n"
        f"Input specifications:\n"
        f"{specs_block}\n\n"
        "Instructions:\n"
        "- Draft mininum 1, max 3 proposed trademark specification for each input specification.\n"
        "- Use the examples as guidance for wording and style.\n"
        "- Aim for wording with a high chance of approval.\n"
        "- Keep the wording concise and aligned with preapproved specification style.\n"
        "- You may change the class only if clearly necessary.\n"
        "- Preserve the original input exactly in the field 'spec'.\n"
        "- Try and follow the examples word for word.\n"
        "- Return structured JSON only."
    )

    response = _call_vertexai(
        prompt,
        response_mime_type="application/json",
        response_schema=DRAFT_SCHEMA
    )

    data = json.loads(response)

    drafted_results = {}
    for item in data.get("items", []):
        spec = item.get("spec")
        class_number = item.get("class_number")
        specifications = item.get("specifications", [])

        if spec and isinstance(class_number, int):
            drafted_results[spec] = {
                "class_number": class_number,
                "specifications": specifications
            }

    return drafted_results

def phase_three_handle_no_matches(specs, supabase: Client, database="IPOS"):
    CLASS_PREDICTION_SCHEMA = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "spec": {"type": "string"},
                        "class_number": {"type": "integer"}
                    },
                    "required": ["spec", "class_number"],
                    "propertyOrdering": ["spec", "class_number"]
                }
            }
        },
        "required": ["items"],
        "propertyOrdering": ["items"]
    }

    cleaned_specs = [s.strip() for s in specs if isinstance(s, str) and s.strip()]
    if not cleaned_specs:
        return {}

    specs_block = "\n".join(f"- {spec}" for spec in cleaned_specs)

    prompt = (
        "You are an expert in trade mark law and NICE classification.\n\n"
        "For each specification below, determine the single best NICE class from 1 to 45.\n\n"
        "Rules:\n"
        "- Goods usually belong to classes 1 to 34.\n"
        "- Services usually belong to classes 35 to 45.\n"
        "- Return one item for every input specification.\n"
        "- Preserve each specification exactly as provided.\n"
        "- Return structured JSON only.\n\n"
        f"Specifications:\n{specs_block}"
    )

    response = _call_vertexai(
        prompt,
        response_mime_type="application/json",
        response_schema=CLASS_PREDICTION_SCHEMA
    )

    data = json.loads(response)

    results = {}
    for item in data.get("items", []):
        spec = (item.get("spec") or "").strip()
        class_number = item.get("class_number")
        if spec and isinstance(class_number, int):
            results[spec] = class_number
    
    predicted_classes = sorted(set(results.values()))

    examples_by_class = {}

    for class_number in predicted_classes:
        response = (
            supabase
            .table(database)
            .select("desc_normalized")
            .eq("class_no", class_number)
            .execute()
        )

        rows = response.data or []
        examples_by_class[class_number] = [
            row["desc_normalized"] for row in rows
        ]
    specs_by_class = defaultdict(list)
    for spec, class_number in results.items():
        specs_by_class[class_number].append(spec)

    final_drafts = {}

    for class_number, specs_in_class in specs_by_class.items():
        class_examples = examples_by_class.get(class_number, [])
        drafted = draft_specs_for_class_batch(
            class_number,
            specs_in_class,
            class_examples
        )
        final_drafts.update(drafted)
    print(final_drafts)
    return final_drafts


##############################################################################
# Phases 1 & 2: CSV Matching and Similarity Search (Local Processing)
##############################################################################

def direct_matching(specs, supabase: Client, database="IPOS"):
    """
    Normalizes each specification to lower case,
    and checks each specification against the preapproved list.
    Returns a tuple:
      - grouped_specs: dictionary grouping preapproved specifications by their NICE classification.
      - non_preapproved: list of specifications not found in the preapproved list.
    """
    grouped_specs = {}
    non_preapproved = []
    
    normalized_specs = [s.strip().lower() for s in specs]

    response = (
        supabase
        .table(database)
        .select("desc_normalized,class_no")
        .in_("desc_normalized", normalized_specs)
        .execute()
    )
    rows = response.data or []
    db_matches = {row["desc_normalized"]: row["class_no"] for row in rows}
    for spec in specs:
        spec_norm = spec.strip().lower()

        if spec_norm in db_matches:
            class_num = db_matches[spec_norm]
            grouped_specs.setdefault(class_num, []).append(spec_norm)
        else:
            non_preapproved.append(spec_norm)
    return grouped_specs, non_preapproved

"""
            From: test@example.com
            To: trademark@company.com
            Subject: Trademark Registration Request

            Dear Trademark Team,

            I would like to register trademarks for the following items:

            1. Organic soaps and cleansers
            2. Mobile phone accessories including cases and chargers
            3. Jewelry made of precious metals
            4. Custom printed stationery
            5. Clothing and footwear for children
            6. Educational games and toys
            7. Online social networking services
            8. Dating services via mobile applications

            Thank you for your assistance.

            Best regards,
            John Smith
"""