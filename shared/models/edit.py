"""
Edit service models
"""
from pydantic import BaseModel


class EditRequest(BaseModel):
    prompt: str
    model: str = "gemini-2.5-flash"
    domain_use_case: str = "general"


class PromptRefinementRequest(BaseModel):
    prompt: str


class MarkdownProcessRequest(BaseModel):
    text: str
    output_format: str = "text"

