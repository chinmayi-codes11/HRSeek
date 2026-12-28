"""Analytics router — HR insights and system metrics."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func, case
from models.db_models import Employee, QueryLog
from services.auth_service import get_db, require_hr
from services.graph_service import get_graph_stats

router = APIRouter()


@router.get("/overview")
async def get_overview(db: Session = Depends(get_db), _hr=Depends(require_hr)):
    total_emp = db.query(Employee).count()
    total_queries = db.query(QueryLog).count()
    avg_latency = db.query(func.avg(QueryLog.latency_ms)).scalar() or 0
    avg_faith = db.query(func.avg(QueryLog.faithfulness_score)).scalar() or 0
    avg_rel = db.query(func.avg(QueryLog.answer_relevance_score)).scalar() or 0
    attrition_count = db.query(Employee).filter(Employee.attrition == "Yes").count()

    return {
        "total_employees": total_emp,
        "total_queries": total_queries,
        "avg_response_time_ms": round(avg_latency, 2),
        "avg_faithfulness": round(avg_faith, 3),
        "avg_answer_relevance": round(avg_rel, 3),
        "attrition_count": attrition_count,
        "attrition_rate": round(attrition_count / max(total_emp, 1) * 100, 2),
    }


@router.get("/departments")
async def dept_analytics(db: Session = Depends(get_db), _hr=Depends(require_hr)):
    results = db.query(
        Employee.department,
        func.count(Employee.id).label("count"),
        func.avg(Employee.monthly_income).label("avg_income"),
        func.avg(Employee.job_satisfaction).label("avg_satisfaction"),
        func.avg(Employee.performance_rating).label("avg_performance"),
        func.sum(case((Employee.attrition == "Yes", 1), else_=0)).label("attrition_count"),
    ).group_by(Employee.department).all()

    return [
        {
            "department": r[0],
            "count": r[1],
            "avg_income": round(r[2] or 0, 0),
            "avg_satisfaction": round(r[3] or 0, 2),
            "avg_performance": round(r[4] or 0, 2),
            "attrition_rate": round((r[5] or 0) / max(r[1], 1) * 100, 1),
        }
        for r in results
    ]


@router.get("/skills")
async def skill_analytics(db: Session = Depends(get_db), _hr=Depends(require_hr)):
    emps = db.query(Employee.skills, Employee.department).all()
    skill_counts = {}
    skill_depts = {}
    for skills_str, dept in emps:
        for skill in (skills_str or "").split("|"):
            skill = skill.strip()
            if skill:
                skill_counts[skill] = skill_counts.get(skill, 0) + 1
                skill_depts.setdefault(skill, set()).add(dept)
    top_skills = sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)[:20]
    return [
        {"skill": s, "count": c, "departments": list(skill_depts.get(s, []))}
        for s, c in top_skills
    ]


@router.get("/availability")
async def availability_stats(db: Session = Depends(get_db), _hr=Depends(require_hr)):
    results = db.query(
        Employee.availability_status,
        func.count(Employee.id).label("count")
    ).group_by(Employee.availability_status).all()
    return [{"status": r[0], "count": r[1]} for r in results]


@router.get("/performance-distribution")
async def performance_distribution(db: Session = Depends(get_db), _hr=Depends(require_hr)):
    results = db.query(
        Employee.performance_rating,
        func.count(Employee.id).label("count")
    ).filter(Employee.performance_rating.isnot(None)).group_by(Employee.performance_rating).order_by(Employee.performance_rating).all()
    labels = {1: "Low", 2: "Below Average", 3: "Excellent", 4: "Outstanding"}
    return [{"rating": r[0], "label": labels.get(r[0], str(r[0])), "count": r[1]} for r in results]


@router.get("/recent-queries")
async def recent_queries(limit: int = 10, db: Session = Depends(get_db), _hr=Depends(require_hr)):
    logs = db.query(QueryLog).order_by(QueryLog.timestamp.desc()).limit(limit).all()
    return [
        {
            "query": l.query_text,
            "retrieval_method": l.retrieval_method,
            "num_results": l.num_results,
            "latency_ms": l.latency_ms,
            "faithfulness": l.faithfulness_score,
            "timestamp": l.timestamp.isoformat() if l.timestamp else None,
        }
        for l in logs
    ]


@router.get("/graph-stats")
async def graph_stats(_hr=Depends(require_hr)):
    return get_graph_stats()
