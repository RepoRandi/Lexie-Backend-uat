"""
Text calculation service models
"""
from pydantic import BaseModel
from typing import List, Optional


class TextChangeCalculationRequest(BaseModel):
    original_text: str
    processed_text: str
    run_boundaries: Optional[List[int]] = None

