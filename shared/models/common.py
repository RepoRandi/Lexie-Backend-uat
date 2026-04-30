"""
Common Pydantic models used across services
"""
from pydantic import BaseModel
from typing import List, Optional


class DemoRequest(BaseModel):
    name: str
    email: str
    company: str
    message: Optional[str] = None


class UserContext(BaseModel):
    user_id: str
    domain_preference: Optional[str] = None


class UserDomainPreference(BaseModel):
    user_id: str
    domain_preference: str

