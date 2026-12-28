"""Jobs router — HR publishes open positions, everyone logged in can browse the published ones."""
from datetime import datetime
from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, field_validator
from sqlalchemy import or_
from sqlalchemy.orm import Session

from models.db_models import Job, User
from services.auth_service import get_db, require_auth, require_hr, ROLE_HR

router = APIRouter()
EMPLOYMENT_TYPES = ["Full-time", "Part-time", "Contract", "Internship"]


class JobIn(BaseModel):
    title: str
    department: Optional[str] = None
    location: Optional[str] = None
    employment_type: Optional[str] = "Full-time"
    description: str
    required_skills: List[str] = []
    is_published: bool = True
    expires_at: Optional[datetime] = None

    @field_validator("title", "description")
    @classmethod
    def _not_blank(cls, v):
        v = (v or "").strip()
        if not v:
            raise ValueError("This field is required")
        return v

    @field_validator("employment_type")
    @classmethod
    def _etype(cls, v):
        if v and v not in EMPLOYMENT_TYPES:
            raise ValueError(f"Employment type must be one of {EMPLOYMENT_TYPES}")
        return v


class JobUpdate(BaseModel):
    title: Optional[str] = None
    department: Optional[str] = None
    location: Optional[str] = None
    employment_type: Optional[str] = None
    description: Optional[str] = None
    required_skills: Optional[List[str]] = None
    is_published: Optional[bool] = None
    expires_at: Optional[datetime] = None


def _skills(items: List[str]) -> str:
    seen, out = set(), []
    for x in items or []:
        x = x.strip().replace("|", "/")[:60]
        if x and x.lower() not in seen:
            seen.add(x.lower())
            out.append(x)
    return "|".join(out[:25])


def _to_dict(j: Job) -> dict:
    return {
        "id": j.id, "title": j.title, "department": j.department, "location": j.location,
        "employment_type": j.employment_type, "description": j.description,
        "required_skills": j.required_skills.split("|") if j.required_skills else [],
        "is_published": bool(j.is_published),
        "posted_by": (j.poster.full_name or j.poster.email) if j.poster else None,
        "created_at": j.created_at.isoformat() if j.created_at else None,
        "expires_at": j.expires_at.isoformat() if j.expires_at else None,
        "expired": bool(j.expires_at and j.expires_at < datetime.utcnow()),
    }


@router.get("/")
async def list_jobs(q: Optional[str] = None, department: Optional[str] = None,
                    user: User = Depends(require_auth), db: Session = Depends(get_db)):
    """HR sees every posting (drafts and expired too); employees only live, published ones."""
    query = db.query(Job)
    if user.role != ROLE_HR:
        query = query.filter(Job.is_published.is_(True),
                             or_(Job.expires_at.is_(None), Job.expires_at >= datetime.utcnow()))
    if department:
        query = query.filter(Job.department == department)
    if q:
        like = f"%{q.strip()}%"
        query = query.filter(or_(Job.title.ilike(like), Job.description.ilike(like), Job.required_skills.ilike(like)))
    rows = query.order_by(Job.created_at.desc()).all()
    return {"total": len(rows), "jobs": [_to_dict(j) for j in rows]}


@router.get("/{job_id}")
async def get_job(job_id: int, user: User = Depends(require_auth), db: Session = Depends(get_db)):
    j = db.query(Job).filter(Job.id == job_id).first()
    live = j and j.is_published and not (j.expires_at and j.expires_at < datetime.utcnow())
    if not j or (user.role != ROLE_HR and not live):
        raise HTTPException(404, "Job not found")
    return _to_dict(j)


@router.post("/", status_code=201)
async def create_job(data: JobIn, hr: User = Depends(require_hr), db: Session = Depends(get_db)):
    j = Job(title=data.title, department=data.department, location=data.location,
            employment_type=data.employment_type, description=data.description,
            required_skills=_skills(data.required_skills), posted_by=hr.id,
            is_published=data.is_published, expires_at=data.expires_at)
    db.add(j)
    db.commit()
    db.refresh(j)
    return _to_dict(j)


@router.put("/{job_id}")
async def update_job(job_id: int, data: JobUpdate, hr: User = Depends(require_hr), db: Session = Depends(get_db)):
    j = db.query(Job).filter(Job.id == job_id).first()
    if not j:
        raise HTTPException(404, "Job not found")
    changes = data.model_dump(exclude_unset=True)
    if "required_skills" in changes:
        changes["required_skills"] = _skills(changes["required_skills"])
    if changes.get("employment_type") and changes["employment_type"] not in EMPLOYMENT_TYPES:
        raise HTTPException(422, f"Employment type must be one of {EMPLOYMENT_TYPES}")
    for k in ("title", "description"):
        if k in changes and not (changes[k] or "").strip():
            raise HTTPException(422, f"{k} cannot be empty")
    for k, v in changes.items():
        setattr(j, k, v)
    db.commit()
    db.refresh(j)
    return _to_dict(j)


@router.delete("/{job_id}")
async def delete_job(job_id: int, hr: User = Depends(require_hr), db: Session = Depends(get_db)):
    j = db.query(Job).filter(Job.id == job_id).first()
    if not j:
        raise HTTPException(404, "Job not found")
    db.delete(j)
    db.commit()
    return {"deleted": job_id}
