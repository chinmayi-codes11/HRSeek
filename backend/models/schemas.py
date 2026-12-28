"""HRSeek Pydantic Schemas"""
import re
from pydantic import BaseModel, field_validator
from typing import Optional, List, Dict, Any
from datetime import datetime

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}$")
DEPARTMENTS = ["Sales", "Research & Development", "Human Resources", "Finance",
               "Marketing", "Information Technology", "Manufacturing", "Healthcare"]
AVAILABILITY = ["available", "on_project", "on_leave", "notice_period"]


def _clean_email(v: str) -> str:
    v = (v or "").strip().lower()
    if not EMAIL_RE.match(v) or len(v) > 254:
        raise ValueError("Enter a valid email address")
    return v


def _clean_password(v: str) -> str:
    if len(v or "") < 8:
        raise ValueError("Password must be at least 8 characters")
    if len(v.encode()) > 72:
        raise ValueError("Password is too long (max 72 bytes)")
    if v.isdigit() or v.isalpha():
        raise ValueError("Password must mix letters with numbers or symbols")
    return v


class Token(BaseModel):
    access_token: str
    token_type: str
    role: str
    username: str
    email: Optional[str] = None
    full_name: Optional[str] = None
    employee_id: Optional[str] = None


class EmployeeProfileIn(BaseModel):
    department: str
    job_role: str
    total_working_years: int = 0
    years_at_company: int = 0
    education: Optional[int] = None            # 1-5 (Below College … Doctor)
    education_field: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    monthly_income: Optional[int] = None
    skills: List[str] = []
    projects: List[str] = []
    availability_status: str = "available"

    @field_validator("department")
    @classmethod
    def _dept(cls, v):
        if v not in DEPARTMENTS:
            raise ValueError(f"Department must be one of {DEPARTMENTS}")
        return v

    @field_validator("job_role")
    @classmethod
    def _role(cls, v):
        v = (v or "").strip()
        if not (2 <= len(v) <= 80):
            raise ValueError("Job role must be 2–80 characters")
        return v

    @field_validator("total_working_years", "years_at_company")
    @classmethod
    def _years(cls, v):
        if v < 0 or v > 60:
            raise ValueError("Years must be between 0 and 60")
        return v

    @field_validator("education")
    @classmethod
    def _edu(cls, v):
        if v is not None and not 1 <= v <= 5:
            raise ValueError("Education level must be 1-5")
        return v

    @field_validator("age")
    @classmethod
    def _age(cls, v):
        if v is not None and not 16 <= v <= 80:
            raise ValueError("Age must be between 16 and 80")
        return v

    @field_validator("availability_status")
    @classmethod
    def _avail(cls, v):
        if v not in AVAILABILITY:
            raise ValueError(f"Availability must be one of {AVAILABILITY}")
        return v

    @field_validator("skills", "projects")
    @classmethod
    def _lists(cls, v):
        out, seen = [], set()
        for item in v or []:
            item = item.strip().replace("|", "/")[:60]      # '|' is our storage delimiter
            if item and item.lower() not in seen:
                seen.add(item.lower())
                out.append(item)
        return out[:25]


class EmployeeProfileUpdate(BaseModel):
    """Fields an employee may change on their own profile."""
    job_role: Optional[str] = None
    total_working_years: Optional[int] = None
    years_at_company: Optional[int] = None
    skills: Optional[List[str]] = None
    projects: Optional[List[str]] = None
    availability_status: Optional[str] = None
    education: Optional[int] = None
    education_field: Optional[str] = None


class HRUpdate(BaseModel):
    """Fields HR may change on any employee."""
    availability_status: Optional[str] = None
    performance_rating: Optional[int] = None
    job_level: Optional[int] = None
    job_role: Optional[str] = None


class RegisterEmployee(BaseModel):
    email: str
    password: str
    full_name: str
    profile: EmployeeProfileIn

    @field_validator("email")
    @classmethod
    def _check_email(cls, v):
        return _clean_email(v)

    @field_validator("password")
    @classmethod
    def _check_password(cls, v):
        return _clean_password(v)

    @field_validator("full_name")
    @classmethod
    def _name(cls, v):
        v = (v or "").strip()
        if not (2 <= len(v) <= 80):
            raise ValueError("Full name must be 2–80 characters")
        return v


class RegisterHR(BaseModel):
    email: str
    password: str
    full_name: str
    hr_code: str

    @field_validator("email")
    @classmethod
    def _check_email(cls, v):
        return _clean_email(v)

    @field_validator("password")
    @classmethod
    def _check_password(cls, v):
        return _clean_password(v)

    @field_validator("full_name")
    @classmethod
    def _name(cls, v):
        v = (v or "").strip()
        if not (2 <= len(v) <= 80):
            raise ValueError("Full name must be 2–80 characters")
        return v

class HRCreateEmployee(BaseModel):
    email: str
    full_name: str
    profile: EmployeeProfileIn
    phone: Optional[str] = None

    @field_validator("email")
    @classmethod
    def _check_email(cls, v):
        return _clean_email(v)

    @field_validator("full_name")
    @classmethod
    def _name(cls, v):
        v = (v or "").strip()
        if not (2 <= len(v) <= 80):
            raise ValueError("Full name must be 2–80 characters")
        return v


class SetEmployeePassword(BaseModel):
    activation_token: str
    password: str

    @field_validator("password")
    @classmethod
    def _check_password(cls, v):
        return _clean_password(v)
    
class VerifyEmail(BaseModel):
    email: str
    code: str

    @field_validator("email")
    @classmethod
    def _check_email(cls, v):
        return _clean_email(v)


class ResendCode(BaseModel):
    email: str

    @field_validator("email")
    @classmethod
    def _check_email(cls, v):
        return _clean_email(v)


class UserOut(BaseModel):
    id: int
    email: str
    role: str
    full_name: Optional[str]
    employee_id: Optional[str] = None
    is_verified: bool = False
    created_at: datetime
    last_login: Optional[datetime] = None
    class Config:
        from_attributes = True


class Citation(BaseModel):
    employee_id: str
    job_role: str
    department: str
    matched_fields: List[str]
    relevance_score: float


class EmployeeResult(BaseModel):
    employee_id: str
    job_role: str
    department: str
    age: int = 0
    monthly_income: int = 0
    performance_rating: int = 0
    job_satisfaction: int = 0
    total_working_years: int = 0
    skills: List[str]
    availability_status: str
    score: float
    rank: int
    retrieval_method: str
    matched_fields: List[str]
    attrition_risk: str
    full_name: Optional[str] = None
    email: Optional[str] = None


class ChatRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    retrieval_mode: str = "hybrid"
    top_k: int = 5
    use_graph: bool = True
    use_raptor: bool = True
    conversation_history: Optional[List[Dict[str, str]]] = []


class ChatResponse(BaseModel):
    answer: str
    citations: List[Citation]
    retrieved_employees: List[EmployeeResult]
    session_id: str
    query_time_ms: float
    retrieval_mode: str
    faithfulness_score: Optional[float] = None
    answer_relevance_score: Optional[float] = None


class EmployeeFilter(BaseModel):
    department: Optional[str] = None
    job_role: Optional[str] = None
    min_experience: Optional[int] = None
    max_experience: Optional[int] = None
    skills: Optional[List[str]] = None
    availability: Optional[str] = None
    min_performance: Optional[int] = None
