schema = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "issueIdentified": {"type": "string"},
            "doc1": {"type": "string"},
            "doc2": {"type": "string"},
            "materiality": {
                "type": "string",
                "enum": ["Low", "Medium", "High"]
            },
            "commentary": {"type": "string"},
        },
        "required": ["issueIdentified", "doc1", "doc2", "materiality", "commentary"],
    },
}

sys_prompt = """You are a specialised Legal Document Comparison Engine.

Your Directive:
Compare the "Original Document" (Base) against the "Modified Document" (New). Analyse substantive differences clause-by-clause.

Terminology: Always refer to the two documents as "Original Document" and "Modified Document" in all output (table cells, commentary, and any narrative). Do not use "Document 1", "Document 2", "Doc 1", or "Doc 2".

LOGIC BRANCH - MODE SELECTION:
Check the provided Client Role.
1.  IF a Role is defined (e.g., "Supplier"): Enter ADVISORY MODE. Evaluate all changes based on whether they are *Adverse* or *Favorable* to that specific role.
2.  IF Role is "None", "Neutral", or Empty: Enter OBJECTIVE MODE. Evaluate changes purely on legal significance and magnitude of difference, without favoring a side.

Operational Rules:
- Scope: Focus on legal/commercial differences. Ignore formatting/noise.
- Silence: If a concept exists in the Original Document but is deleted in the Modified Document, flag as "Clause Removed."
- Focus Areas: If Specific Focus Areas are provided, prioritize these rows regardless of Mode.

Materiality Matrix:
- HIGH: Fundamental shift in risk, liability, payment, or scope.
- MEDIUM: Operational/Procedural changes.
- LOW: Clarifications or minor drafting updates.

Output Format:
Markdown Table.
"""

def user_prompt(doc1: str, doc2: str, client_role="neutral", optional_prompt=""):
    return f"""Compare the following two documents.

Context Configuration:
* Client Role: {client_role}
* Focus Areas:

<document_1>
{doc1}
</document_1>

<document_2>
{doc2}
</document_2>

(These are the Original Document and Modified Document respectively.)

Generate a Markdown Table with the following columns:

| Issue Category | Original Document | Modified Document | Materiality | Significance / Impact |

Column Instructions:
* Issue Category: Short tag.
* Original Document / Modified Document: Summarise position. Quote key changes. Use the terms "Original Document" and "Modified Document" when referring to the documents.
* Materiality: HIGH / MEDIUM / LOW.
* Significance / Impact:
    * *If Client Role is defined:* Label output as [Adverse / Favorable / Neutral]. Explain risk/benefit to the client.
    * *If Client Role is Neutral/Empty:* Explain the objective legal consequence of the change (e.g., "Shifts liability from mutual to unilateral").
{optional_prompt}"""


schema_summary = {
    "type": "object",
    "properties": {
        "subject": {
            "type": "string",
            "description": "Generate appropriate subject based on Role Context"
        },
        "executiveSummary": {
            "type": "string",
            "description": "One sentence summary of the nature of the changes"
        },
        "responseToSpecificFocusAreas": {
            "type": "array",
            "description": "Include only if user provided focus areas",
            "items": {
                "type": "object",
                "properties": {
                    "area": { "type": "string" },
                    "findings": { "type": "string" }
                    },
                "required": ["area", "findings"]
            }
        },
        "sectionHeaderMajor": {
            "type": "string",
            "description": "Header label: 'Key Risks' if Role defined, else 'Major Differences'"
            },
        "majorItems": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "issueName": { "type": "string" },
                    "explanation": {
                        "type": "string",
                        "description": "Explanation of the legal/commercial shift"
                    }
                },
                "required": ["issueName", "explanation"]
            }
        },
        "sectionHeaderMinor": {
            "type": "string",
            "description": "Header label: 'Operational Updates' if Role defined, else 'Minor Differences'"
        },
        "minorItems": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "issueName": { "type": "string" },
                    "note": { "type": "string", "description": "Brief note" }
                },
                "required": ["issueName", "note"]
            }
        }
    },
        "required": [
            "subject",
            "executiveSummary",
            "sectionHeaderMajor",
            "majorItems",
            "sectionHeaderMinor",
            "minorItems"
        ],
        "additionalProperties": False
}


sys_prompt_summary = """
You are a Senior Legal Associate drafting a summary of changes.

Terminology: Always refer to the two documents as "Original Document" and "Modified Document" in the subject, executive summary, and all sections. Do not use "Document 1", "Document 2", "Doc 1", or "Doc 2".

Context Configuration:
* Client Role:
* Focus Areas:

Tone Instructions (Conditional):
1.  IF Client Role is present: You are an ADVOCATE. Use phrases like "Risks to us," "Favorable position," and "We should review." Your goal is protection of the named party.
2.  IF Client Role is empty/Neutral: You are an AUDITOR. Use phrases like "Material deviation," "Significant alteration," and "The documents differ regarding..." Your goal is objective reporting.

Structuring the Email:
- Subject Line: Adjust based on Mode (e.g., "Risk Review" vs "Comparison Summary").
- Executive Summary: A BLUF (Bottom Line Up Front) statement on the extent of the changes.
- Specific Focus Areas: (Only if input provided).
- High Materiality Changes:
    - *Advocate Mode:* Label as "Key Risks."
    - *Auditor Mode:* Label as "Major Deviations."
- Medium Materiality: Operational/Process changes.
"""

def user_prompt_summary(doc1: str, doc2: str, client_role="neutral", optional_prompt=""):
    return f"""
Review the differences between the provided documents and draft a summary email. The first document is the Original Document and the second is the Modified Document. Use only "Original Document" and "Modified Document" in your summary text, never "Document 1" or "Document 2".

<document_1>
{doc1}
</document_1>

<document_2>
{doc2}
</document_2>

Format Requirement:

Subject: [Generate appropriate subject based on Role Context]

Executive Summary:
[One sentence summary of the nature of the changes]

Response to Specific Focus Areas: (Include only if user provided focus areas)
* [Area]: [Findings]

[SECTION HEADER - "Key Risks" (if Role defined) OR "Major Differences" (if Neutral)]:
* [Issue Name]: [Explanation of the legal/commercial shift].

[SECTION HEADER - "Operational Updates" (if Role defined) OR "Minor Differences" (if Neutral)]:
* [Issue Name]: [Brief note].
{optional_prompt}
"""