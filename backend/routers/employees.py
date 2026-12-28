"""Employees router — HR database management, employee self-service, limited directory."""
import csv, io
from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException, Query, BackgroundTasks
from fastapi.responses import Response
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from models.db_models import Employee, User
from models.schemas import EmployeeProfileUpdate, HRUpdate, AVAILABILITY
from services.auth_service import get_db, require_auth, require_hr, require_employee
from services.db_service import refresh_profile_document, SKILL_MAP, ROLES_MAP, EDU_FIELDS, EDU_MAP
from services.sync_service import sync_employee_everywhere

router = APIRouter()


# ─── helpers ─────────────────────────────────────────────────────────────────
def _clean_list(items: List[str]) -> List[str]:
    out, seen = [], set()
    for item in items or []:
        item = item.strip().replace("|", "/")[:60]
        if item and item.lower() not in seen:
            seen.add(item.lower())
            out.append(item)
    return out[:25]


def _search_filter(q, term: str):
    like = f"%{term.strip()}%"
    return q.filter(or_(Employee.full_name.ilike(like), Employee.job_role.ilike(like),
                        Employee.employee_id.ilike(like), Employee.skills.ilike(like),
                        Employee.email.ilike(like), Employee.phone.ilike(like)))


def _emp_to_dict(emp: Employee) -> dict:
    """Full record — HR only."""
    return {
        "employee_id": emp.employee_id,
        "full_name": emp.full_name,
        "email": emp.email,
        "phone": emp.phone,
        "source": emp.source or "seed",
        "registered_at": emp.created_at.isoformat() if emp.created_at else None,
        "age": emp.age,
        "department": emp.department,
        "job_role": emp.job_role,
        "job_level": emp.job_level,
        "monthly_income": emp.monthly_income,
        "total_working_years": emp.total_working_years or 0,
        "years_at_company": emp.years_at_company or 0,
        "performance_rating": emp.performance_rating,
        "job_satisfaction": emp.job_satisfaction,
        "work_life_balance": emp.work_life_balance,
        "skills": emp.skills.split("|") if emp.skills else [],
        "projects": emp.projects.split("|") if emp.projects else [],
        "availability_status": emp.availability_status,
        "attrition": emp.attrition,
        "gender": emp.gender,
        "education": emp.education,
        "education_field": emp.education_field,
        "over_time": emp.over_time,
        "business_travel": emp.business_travel,
    }


def _public_dict(emp: Employee) -> dict:
    """What colleagues may see — no pay, performance, attrition, email or demographics."""
    return {
        "employee_id": emp.employee_id,
        "full_name": emp.full_name,
        "department": emp.department,
        "job_role": emp.job_role,
        "total_working_years": emp.total_working_years or 0,
        "skills": emp.skills.split("|") if emp.skills else [],
        "projects": emp.projects.split("|") if emp.projects else [],
        "availability_status": emp.availability_status,
    }


def _self_dict(emp: Employee) -> dict:
    d = _public_dict(emp)
    d.update({"email": emp.email, "education": emp.education, "education_field": emp.education_field,
              "years_at_company": emp.years_at_company or 0, "source": emp.source})
    return d


def _commit_and_sync(db: Session, emp: Employee):
    refresh_profile_document(db, emp)
    sync_employee_everywhere(emp)


# ─── Public: lists used by the registration form (no login needed, contains no personal data) ───
@router.get("/taxonomy")
async def taxonomy():
    return {"departments": list(SKILL_MAP.keys()), "skills": SKILL_MAP, "roles": ROLES_MAP,
            "education_fields": EDU_FIELDS, "education_levels": EDU_MAP, "availability": AVAILABILITY}


# ─── Employee self-service ───────────────────────────────────────────────────
@router.get("/me")
async def my_profile(user: User = Depends(require_employee), db: Session = Depends(get_db)):
    emp = db.query(Employee).filter(Employee.employee_id == user.employee_id).first()
    if not emp:
        raise HTTPException(404, "Your employee profile was not found")
    return _self_dict(emp)


@router.put("/me")
async def update_my_profile(data: EmployeeProfileUpdate, user: User = Depends(require_employee),
                            db: Session = Depends(get_db)):
    emp = db.query(Employee).filter(Employee.employee_id == user.employee_id).first()
    if not emp:
        raise HTTPException(404, "Your employee profile was not found")
    if data.job_role is not None:
        role = data.job_role.strip()
        if not 2 <= len(role) <= 80:
            raise HTTPException(422, "Job role must be 2–80 characters")
        emp.job_role = role
    for field in ("total_working_years", "years_at_company"):
        v = getattr(data, field)
        if v is not None:
            if not 0 <= v <= 60:
                raise HTTPException(422, "Years must be between 0 and 60")
            setattr(emp, field, v)
    if data.availability_status is not None:
        if data.availability_status not in AVAILABILITY:
            raise HTTPException(422, f"Availability must be one of {AVAILABILITY}")
        emp.availability_status = data.availability_status
    if data.education is not None:
        if not 1 <= data.education <= 5:
            raise HTTPException(422, "Education level must be 1-5")
        emp.education = data.education
    if data.education_field is not None:
        emp.education_field = data.education_field.strip()[:80]
    if data.skills is not None:
        emp.skills = "|".join(_clean_list(data.skills))
    if data.projects is not None:
        emp.projects = "|".join(_clean_list(data.projects))
    _commit_and_sync(db, emp)
    return _self_dict(emp)


# ─── Directory (any logged-in user) ──────────────────────────────────────────
@router.get("/directory")
async def directory(
    department: Optional[str] = None, q: Optional[str] = None,
    availability: Optional[str] = None,
    limit: int = Query(default=50, le=200), offset: int = 0,
    user: User = Depends(require_auth), db: Session = Depends(get_db),
):
    query = db.query(Employee)
    if department:
        query = query.filter(Employee.department == department)
    if availability == "on_project":
        query = query.filter(Employee.availability_status.in_(["on_project", "busy"]))
    elif availability:
        query = query.filter(Employee.availability_status == availability)
    if q:
        query = _search_filter(query, q)
    total = query.count()
    rows = query.order_by(Employee.id).offset(offset).limit(limit).all()
    return {"total": total, "employees": [_public_dict(e) for e in rows], "limit": limit, "offset": offset}


@router.get("/departments")
async def get_departments(user: User = Depends(require_auth), db: Session = Depends(get_db)):
    results = db.query(Employee.department, func.count(Employee.id)).group_by(Employee.department).all()
    return [{"department": r[0], "count": r[1]} for r in results]


@router.get("/roles")
async def get_roles(user: User = Depends(require_auth), db: Session = Depends(get_db)):
    results = db.query(Employee.job_role, func.count(Employee.id)).group_by(Employee.job_role).all()
    return [{"role": r[0], "count": r[1]} for r in sorted(results, key=lambda x: x[1], reverse=True)]


# ─── HR-only ─────────────────────────────────────────────────────────────────
@router.get("/")
async def list_employees(
    department: Optional[str] = None, job_role: Optional[str] = None,
    availability: Optional[str] = None, min_performance: Optional[int] = None,
    source: Optional[str] = Query(default=None, description="seed | registered"),
    q: Optional[str] = None,
    limit: int = Query(default=50, le=200), offset: int = 0,
    hr: User = Depends(require_hr), db: Session = Depends(get_db),
):
    query = db.query(Employee)
    if department:
        query = query.filter(Employee.department == department)
    if job_role:
        query = query.filter(Employee.job_role.ilike(f"%{job_role}%"))
    if availability == "on_project":
        query = query.filter(Employee.availability_status.in_(["on_project", "busy"]))
    elif availability:
        query = query.filter(Employee.availability_status == availability)
    if min_performance:
        query = query.filter(Employee.performance_rating >= min_performance)
    if source:
        query = query.filter(Employee.source == source)
    if q:
        query = _search_filter(query, q)
    total = query.count()
    # newest registrations first so HR sees new sign-ups straight away
    rows = query.order_by(Employee.id.desc()).offset(offset).limit(limit).all()
    return {"total": total, "employees": [_emp_to_dict(e) for e in rows], "limit": limit, "offset": offset}


@router.get("/stats")
async def employee_stats(hr: User = Depends(require_hr), db: Session = Depends(get_db)):
    total = db.query(Employee).count()
    registered = db.query(Employee).filter(Employee.source == "registered").count()
    users_by_role = dict(db.query(User.role, func.count(User.id)).filter(User.is_verified == True)  # noqa: E712
                         .group_by(User.role).all())
    pending = db.query(User).filter(User.is_verified == False).count()  # noqa: E712
    return {"total_employees": total, "seeded": total - registered, "registered": registered,
            "hr_accounts": users_by_role.get("hr", 0), "employee_accounts": users_by_role.get("employee", 0),
            "pending_verification": pending}


def _rebuild_everything():
    import logging
    log = logging.getLogger(__name__)
    try:
        from services.db_service import init_db
        from services.vector_service import init_vector_store
        from services.graph_service import init_knowledge_graph
        init_db()                        # tops the table up to 1,470 imported employees if any are missing
        init_vector_store(force=True)    # full rebuild of BM25 + ChromaDB + RAPTOR
        init_knowledge_graph()
        log.info("✅ Rebuild finished")
    except Exception as e:
        log.error(f"Rebuild failed: {e}", exc_info=True)


@router.post("/reindex")
async def reindex(background: BackgroundTasks, hr: User = Depends(require_hr)):
    """Repair: restore missing imported employees and rebuild the whole search index (runs in the background;
    watch /api/health for the counts to match)."""
    background.add_task(_rebuild_everything)
    return {"message": "Rebuild started. It takes 1–3 minutes; counts appear on /api/health."}


@router.get("/users")
async def list_accounts(hr: User = Depends(require_hr), db: Session = Depends(get_db)):
    rows = db.query(User).order_by(User.created_at.desc()).all()
    return [{
        "email": u.email, "full_name": u.full_name, "role": u.role, "employee_id": u.employee_id,
        "verified": bool(u.is_verified), "active": bool(u.is_active),
        "created_at": u.created_at.isoformat() if u.created_at else None,
        "last_login": u.last_login.isoformat() if u.last_login else None,
    } for u in rows]


def _csv_safe(v):
    s = "" if v is None else str(v)
    return "'" + s if s[:1] in ("=", "+", "-", "@") else s       # block spreadsheet formula injection


@router.get("/export.csv")
async def export_csv(hr: User = Depends(require_hr), db: Session = Depends(get_db)):
    cols = ["employee_id", "full_name", "email", "phone", "source", "registered_at", "department", "job_role",
            "job_level", "age", "gender", "total_working_years", "years_at_company", "monthly_income",
            "performance_rating", "availability_status", "skills", "projects"]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(cols)
    for e in db.query(Employee).order_by(Employee.id).all():
        d = _emp_to_dict(e)
        d["skills"], d["projects"] = ", ".join(d["skills"]), ", ".join(d["projects"])
        w.writerow([_csv_safe(d.get(c)) for c in cols])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=hrseek_employees.csv"})


@router.get("/{employee_id}")
async def get_employee(employee_id: str, hr: User = Depends(require_hr), db: Session = Depends(get_db)):
    emp = db.query(Employee).filter(Employee.employee_id == employee_id).first()
    if not emp:
        raise HTTPException(404, "Employee not found")
    return _emp_to_dict(emp)


@router.put("/{employee_id}")
async def hr_update_employee(employee_id: str, data: HRUpdate, hr: User = Depends(require_hr),
                             db: Session = Depends(get_db)):
    emp = db.query(Employee).filter(Employee.employee_id == employee_id).first()
    if not emp:
        raise HTTPException(404, "Employee not found")
    if data.availability_status is not None:
        if data.availability_status not in AVAILABILITY:
            raise HTTPException(422, f"Availability must be one of {AVAILABILITY}")
        emp.availability_status = data.availability_status
    if data.performance_rating is not None:
        if not 1 <= data.performance_rating <= 4:
            raise HTTPException(422, "Performance rating must be 1-4")
        emp.performance_rating = data.performance_rating
    if data.job_level is not None:
        if not 1 <= data.job_level <= 5:
            raise HTTPException(422, "Job level must be 1-5")
        emp.job_level = data.job_level
    if data.job_role is not None and 2 <= len(data.job_role.strip()) <= 80:
        emp.job_role = data.job_role.strip()
    _commit_and_sync(db, emp)
    return _emp_to_dict(emp)
