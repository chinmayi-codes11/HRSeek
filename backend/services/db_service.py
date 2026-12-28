"""
HRSeek Database Service
Gap 2: SQLite + SQLAlchemy replaces flat JSON with 1,470 IBM HR-style profiles.
"""
import os, random, logging, secrets
from datetime import datetime
from sqlalchemy import create_engine, inspect, text, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker, Session
from models.db_models import Base, Employee, User, QueryLog, EmailVerification, Job, Message
from passlib.context import CryptContext

logger = logging.getLogger(__name__)

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_db_url(url: str) -> str:
    """Relative SQLite paths are anchored to the backend folder, so the SAME database file is used
    no matter which directory you start uvicorn from (this used to create a fresh, empty DB)."""
    if url.startswith("sqlite:///./"):
        return "sqlite:///" + os.path.join(BACKEND_DIR, url[len("sqlite:///./"):])
    return url


DB_URL = _resolve_db_url(os.getenv("DATABASE_URL") or f"sqlite:///{os.path.join(BACKEND_DIR, 'hrseek.db')}")
if DB_URL.startswith("postgres://"):            # some hosts still hand out the old scheme
    DB_URL = DB_URL.replace("postgres://", "postgresql://", 1)
_connect_args = {"check_same_thread": False} if DB_URL.startswith("sqlite") else {}
engine = create_engine(DB_URL, connect_args=_connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# ─── Skill & Role Taxonomies (from HuggingFace job-skill-set dataset) ─────────
SKILL_MAP = {
    "Sales": ["CRM","Salesforce","Negotiation","Lead Generation","B2B Sales","Account Management","Excel","PowerPoint","Cold Calling","Pipeline Management","Presentation Skills"],
    "Research & Development": ["Python","R","MATLAB","Machine Learning","Deep Learning","TensorFlow","PyTorch","Data Analysis","Statistics","Scikit-learn","NLP","Computer Vision","SQL","Jupyter","RAG","LLMs","Transformers","BERT"],
    "Human Resources": ["HR Management","Talent Acquisition","Performance Management","HRIS","SAP HR","Workday","Employee Relations","Onboarding","Labor Law","Compensation & Benefits","DEI","Payroll"],
    "Finance": ["Financial Modeling","Excel","SAP","Budgeting","Forecasting","ERP","Accounting","Risk Analysis","Audit","Power BI","Tableau","Bloomberg Terminal"],
    "Marketing": ["Digital Marketing","SEO","Google Analytics","Social Media","Content Marketing","HubSpot","Email Marketing","A/B Testing","Adobe Creative Suite","Market Research","Branding"],
    "Information Technology": ["Java","Python","JavaScript","React","Node.js","Docker","Kubernetes","AWS","Azure","SQL","MongoDB","REST APIs","Git","CI/CD","Linux","Microservices","TypeScript","GraphQL","Spring Boot","Kafka"],
    "Manufacturing": ["Lean Manufacturing","Six Sigma","AutoCAD","Quality Control","Supply Chain","ERP","Production Planning","ISO 9001","FMEA","PLC Programming","CAD/CAM"],
    "Healthcare": ["Patient Care","EMR/EHR","Medical Coding","HIPAA","Clinical Research","Pharmacology","Lab Management","ICD-10","DICOM","Healthcare Analytics"],
}
PROJECTS_MAP = {
    "Sales": ["Q3 Revenue Drive","Enterprise Client Expansion","CRM Migration","APAC Market Entry","Partner Ecosystem Build","SMB Outreach Campaign"],
    "Research & Development": ["LLM Fine-tuning Research","Recommendation Engine v2","AutoML Pipeline","NLP Sentiment Analysis","CV Object Detection","RAG System Prototype","Generative AI PoC","Knowledge Graph Build"],
    "Human Resources": ["Talent Pipeline Overhaul","Automated Onboarding","DEI Initiative","Performance Review Automation","Employee Wellness Program","HR Analytics Dashboard"],
    "Finance": ["Annual Budget Forecast","ERP Implementation","Financial Dashboard v3","Cost Reduction Initiative","Audit Automation","FP&A Model"],
    "Marketing": ["Brand Refresh Campaign","SEO Overhaul","Product Launch Q4","Social Media Strategy","Influencer Partnership","Growth Hacking Initiative"],
    "Information Technology": ["Cloud Migration","Microservices Refactor","DevOps Pipeline","Data Warehouse Build","API Gateway Implementation","Security Audit","ML Platform","Observability Stack"],
    "Manufacturing": ["Lean Process Implementation","ISO-9001 Certification","ERP Upgrade","Smart Factory PoC","Quality Dashboard"],
    "Healthcare": ["EMR Integration","Telemedicine Platform","Clinical Trial Support","Drug Inventory System","Patient Analytics"],
}
ROLES_MAP = {
    "Sales": ["Sales Executive","Sales Representative","Sales Manager","Account Manager","Business Development Manager","Regional Sales Lead"],
    "Research & Development": ["Research Scientist","ML Engineer","Data Scientist","Software Engineer","Senior Data Scientist","AI Researcher","NLP Engineer","MLOps Engineer"],
    "Human Resources": ["HR Manager","HR Executive","HR Specialist","Recruiter","HR Analyst","HRBP","Talent Acquisition Lead"],
    "Finance": ["Finance Manager","Finance Executive","Financial Analyst","Accountant","Controller","FP&A Analyst"],
    "Marketing": ["Marketing Executive","Marketing Manager","Digital Marketer","Content Strategist","Brand Manager","Growth Marketer"],
    "Information Technology": ["Software Engineer","Senior Software Engineer","DevOps Engineer","Backend Developer","Full Stack Developer","Cloud Architect","Data Engineer","Security Engineer","Engineering Manager","Tech Lead"],
    "Manufacturing": ["Manufacturing Engineer","Process Engineer","Quality Analyst","Production Manager","Industrial Engineer"],
    "Healthcare": ["Healthcare Specialist","Clinical Analyst","Medical Coordinator","Lab Technician","Healthcare Data Analyst"],
}
EDU_FIELDS = {
    "Research & Development": ["Computer Science","Life Sciences","Technical Degree","Mathematics"],
    "Sales": ["Marketing","Business","Life Sciences","Other"],
    "Human Resources": ["Human Resources","Business","Psychology"],
    "Finance": ["Finance","Business","Accounting","Economics"],
    "Marketing": ["Marketing","Business","Communication","Psychology"],
    "Information Technology": ["Computer Science","Technical Degree","Mathematics","Engineering"],
    "Manufacturing": ["Technical Degree","Engineering","Life Sciences","Mechanical Engineering"],
    "Healthcare": ["Life Sciences","Medical Sciences","Biology","Nursing"],
}
SAT_MAP = {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}
EDU_MAP = {1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor"}
AVAIL_MAP = {"available": "Available", "on_project": "On Project", "on_leave": "On Leave", "notice_period": "Notice Period"}


def _lvl(value, none="Not rated yet") -> str:
    return SAT_MAP.get(value, none) if value else none


def _num(value, none="N/A"):
    return none if value is None else value


def build_profile_document(emp) -> str:
    """Build rich natural-language profile document for RAG ingestion.
    Gap 4: Level-1 chunk for RAPTOR hierarchy.
    Gap 3: Metadata embedded for source grounding.
    Works for both seeded profiles (all fields present) and self-registered
    employees (fields they did not provide are reported as unknown, never invented).
    """
    skills_list = emp.skills.split("|") if emp.skills else []
    projects_list = emp.projects.split("|") if emp.projects else []
    skills_str = ", ".join(skills_list) if skills_list else "General business skills"
    projects_str = ", ".join(projects_list) if projects_list else "Various internal projects"
    edu_str = EDU_MAP.get(emp.education, "Not specified")
    avail_str = AVAIL_MAP.get(emp.availability_status, emp.availability_status)
    income_str = f"${emp.monthly_income:,}" if emp.monthly_income else "Not disclosed"
    if emp.attrition == "Yes":
        attr_str = "High"
    elif emp.attrition == "No":
        attr_str = "Low"
    else:
        attr_str = "Unknown"

    header = f"Employee Profile ID: {emp.employee_id}\n"
    if getattr(emp, "full_name", None):
        header += f"Name: {emp.full_name}\n"

    return (
        header +
        f"Job Role: {emp.job_role} | Department: {emp.department} | Job Level: {_num(emp.job_level)}\n"
        f"Age: {_num(emp.age)} | Gender: {_num(emp.gender)} | Marital Status: {_num(emp.marital_status)}\n"
        f"Education: {edu_str} in {_num(emp.education_field, 'Not specified')}\n"
        f"Total Work Experience: {_num(emp.total_working_years, 0)} years | Years at Company: {_num(emp.years_at_company, 0)} years\n"
        f"Years in Current Role: {_num(emp.years_in_current_role, 0)} | Previous Companies: {_num(emp.num_companies_worked)}\n"
        f"Monthly Income: {income_str} | Stock Option Level: {_num(emp.stock_option_level)}\n"
        f"Performance Rating: {_lvl(emp.performance_rating)} | Job Satisfaction: {_lvl(emp.job_satisfaction, 'Not surveyed')}\n"
        f"Work-Life Balance: {_lvl(emp.work_life_balance, 'Not surveyed')} | Environment Satisfaction: {_lvl(emp.environment_satisfaction, 'Not surveyed')}\n"
        f"Overtime: {_num(emp.over_time)} | Business Travel: {_num(emp.business_travel)}\n"
        f"Distance from Home: {_num(emp.distance_from_home)} km | Availability: {avail_str}\n"
        f"Technical Skills & Competencies: {skills_str}\n"
        f"Projects Worked On: {projects_str}\n"
        f"Attrition Risk: {attr_str}\n"
        f"Salary Hike: {_num(emp.percent_salary_hike)}% | Training Sessions Last Year: {_num(emp.training_times_last_year)}\n"
        f"Years with Current Manager: {_num(emp.years_with_curr_manager)} | Years Since Last Promotion: {_num(emp.years_since_last_promotion)}"
    )


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


SEED_COUNT = 1470


def _seed_employees(db: Session):
    """Guarantee employees EMP0001–EMP1470 exist. Safe to run on every start:
    it only inserts the ones that are missing (so a half-filled database is topped up to 1,470),
    never touches existing rows, and the generator is deterministic (seed 42)."""
    existing_ids = {eid for (eid,) in db.query(Employee.employee_id).all()}
    missing = {i for i in range(1, SEED_COUNT + 1) if f"EMP{i:04d}" not in existing_ids}
    if not missing:
        logger.info(f"✅ Employee table OK: {len(existing_ids)} rows ({SEED_COUNT} imported profiles present)")
        _ensure_profile_documents(db)
        return
    logger.warning(f"⚠️  {len(missing)} of {SEED_COUNT} imported employees are missing — adding them now")
    depts = list(SKILL_MAP.keys())
    travels = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
    genders = ["Male", "Female"]
    marital = ["Single", "Married", "Divorced"]
    avail_opts = ["available", "on_project", "on_leave", "notice_period"]
    random.seed(42)
    batch = []

    for i in range(1, SEED_COUNT + 1):
        dept = random.choice(depts)
        role = random.choice(ROLES_MAP[dept])
        edu_field = random.choice(EDU_FIELDS.get(dept, ["Other"]))
        exp = random.randint(0, 40)
        at_co = random.randint(0, min(exp, 20))
        in_role = random.randint(0, max(at_co, 1))
        level = min(5, max(1, exp // 8 + 1))
        base_income = {1: 2000, 2: 4500, 3: 8000, 4: 14000, 5: 22000}[level]
        income = base_income + random.randint(-800, 3000) + (exp * 90)

        dept_skills = SKILL_MAP.get(dept, ["Communication"])
        num_skills = random.randint(3, min(8, len(dept_skills)))
        emp_skills = random.sample(dept_skills, num_skills)

        dept_projects = PROJECTS_MAP.get(dept, ["Internal Project"])
        num_proj = random.randint(1, min(4, len(dept_projects)))
        emp_projects = random.sample(dept_projects, num_proj)

        perf = random.choices([1, 2, 3, 4], weights=[2, 10, 60, 28])[0]
        sat = random.choices([1, 2, 3, 4], weights=[10, 20, 40, 30])[0]
        attr = "Yes" if random.random() < (0.25 if perf < 3 else 0.08) else "No"
        av = "notice_period" if attr == "Yes" else random.choices(avail_opts, weights=[50, 30, 10, 10])[0]

        emp = Employee(
            employee_id=f"EMP{i:04d}",
            age=random.randint(18, 60),
            attrition=attr,
            business_travel=random.choice(travels),
            daily_rate=random.randint(100, 1500),
            department=dept,
            distance_from_home=random.randint(1, 30),
            education=random.randint(1, 5),
            education_field=edu_field,
            environment_satisfaction=random.choices([1, 2, 3, 4], weights=[8, 22, 40, 30])[0],
            gender=random.choice(genders),
            hourly_rate=random.randint(30, 100),
            job_involvement=random.choices([1, 2, 3, 4], weights=[5, 15, 50, 30])[0],
            job_level=level,
            job_role=role,
            job_satisfaction=sat,
            marital_status=random.choice(marital),
            monthly_income=max(1009, income),
            monthly_rate=random.randint(2000, 27000),
            num_companies_worked=random.randint(0, 9),
            over_time=random.choice(["Yes", "No"]),
            percent_salary_hike=random.randint(11, 25),
            performance_rating=perf,
            relationship_satisfaction=random.choices([1, 2, 3, 4], weights=[8, 18, 42, 32])[0],
            stock_option_level=random.randint(0, 3),
            total_working_years=exp,
            training_times_last_year=random.randint(0, 6),
            work_life_balance=random.choices([1, 2, 3, 4], weights=[5, 20, 45, 30])[0],
            years_at_company=at_co,
            years_in_current_role=in_role,
            years_since_last_promotion=random.randint(0, 15),
            years_with_curr_manager=random.randint(0, 17),
            skills="|".join(emp_skills),
            projects="|".join(emp_projects),
            availability_status=av,
            source="seed",
        )
        if i in missing:                 # the random stream is consumed for every i, so rows stay identical
            batch.append(emp)

    db.bulk_save_objects(batch)
    db.commit()
    _ensure_profile_documents(db)
    logger.info(f"✅ Seeded {len(batch)} employees — table now holds {db.query(Employee).count()} rows")


def _ensure_profile_documents(db: Session):
    """Build the RAG text for any employee that doesn't have one yet."""
    rows = db.query(Employee).filter(or_(Employee.profile_document.is_(None), Employee.profile_document == "")).all()
    for emp in rows:
        emp.profile_document = build_profile_document(emp)
    if rows:
        db.commit()
        logger.info(f"✅ Built {len(rows)} missing profile documents")


# ─── Schema migration (adds new columns to databases created by older versions) ──
def _migrate_schema():
    insp = inspect(engine)
    wanted = {
        "employees": {
            "full_name": "VARCHAR",
            "email": "VARCHAR",
            "phone": "VARCHAR",
            "source": "VARCHAR DEFAULT 'seed'",
            "created_at": "TIMESTAMP",
        },
        "users": {
            "employee_id": "VARCHAR",
            "is_verified": "BOOLEAN DEFAULT FALSE",
            "pending_profile": "TEXT",
            "last_login": "TIMESTAMP",
        },
    }
    with engine.begin() as conn:
        for table, cols in wanted.items():
            existing = {c["name"] for c in insp.get_columns(table)}
            for name, ddl in cols.items():
                if name not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))
                    logger.info(f"🛠  Migrated: {table}.{name} added")
                    if (table, name) == ("users", "is_verified"):
                        # accounts created before email verification existed are already trusted
                        conn.execute(text("UPDATE users SET is_verified = TRUE"))
        conn.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS ux_employees_email ON employees (email)"))
        conn.execute(text("UPDATE employees SET source = 'seed' WHERE source IS NULL"))


def _cleanup_legacy_users(db: Session):
    """Old versions shipped demo accounts with public passwords (admin123 etc.).
    They can no longer log in: accounts with no history are deleted; accounts that authored messages or
    job posts are kept (so that history is not lost) but disabled with an unusable password.
    Other legacy roles are mapped onto the new hr / employee roles."""
    demo = db.query(User).filter(User.email.in_(["admin@hrseek.ai", "hr@hrseek.ai", "view@hrseek.ai"])).all()
    removed = disabled = 0
    for u in demo:
        has_history = (db.query(Message).filter((Message.sender_user_id == u.id) | (Message.recipient_user_id == u.id)).count()
                       or db.query(Job).filter(Job.posted_by == u.id).count())
        if has_history:
            u.is_active = False
            u.hashed_password = pwd_context.hash(secrets.token_urlsafe(32))
            disabled += 1
        else:
            db.query(QueryLog).filter(QueryLog.user_id == u.id).update({QueryLog.user_id: None})
            db.delete(u)
            removed += 1
    for u in db.query(User).filter(User.role.in_(["admin", "hr_manager", "viewer"])).all():
        u.role = "hr" if u.role in ("admin", "hr_manager") else "employee"
        u.is_verified = True
    db.commit()
    if demo:
        logger.warning(f"🔐 Legacy demo accounts: {removed} removed, {disabled} disabled (kept only for message/job history)")


def _bootstrap_hr(db: Session):
    """Create the first HR account from env vars so there is someone who can log in on a fresh install."""
    email = (os.getenv("BOOTSTRAP_HR_EMAIL") or "").strip().lower()
    password = os.getenv("BOOTSTRAP_HR_PASSWORD") or ""
    if not email or not password:
        if db.query(User).filter(User.role == "hr").count() == 0:
            logger.warning("⚠️  No HR account exists. Set BOOTSTRAP_HR_EMAIL / BOOTSTRAP_HR_PASSWORD "
                           "or register one with HR_SIGNUP_CODE.")
        return
    if db.query(User).filter(User.email == email).first():
        return
    db.add(User(username=email, email=email, hashed_password=pwd_context.hash(password),
                role="hr", full_name=os.getenv("BOOTSTRAP_HR_NAME", "HR Admin"),
                is_active=True, is_verified=True))
    db.commit()
    logger.info(f"✅ Bootstrap HR account created: {email}")


# ─── Employee creation for self-registered people ────────────────────────────
def _next_employee_number(db: Session) -> int:
    nums = []
    for (eid,) in db.query(Employee.employee_id).all():
        try:
            nums.append(int(str(eid).replace("EMP", "")))
        except ValueError:
            pass
    return max(max(nums) if nums else 0, SEED_COUNT) + 1


def create_registered_employee(db: Session, *, email: str, full_name: str, profile: dict) -> Employee:
    """Insert a new employee row (same table as the 1,470 seeded ones) and build its RAG profile document.
    Retries if two people register at the same moment and collide on the generated ID."""
    for _ in range(5):
        emp = Employee(
            employee_id=f"EMP{_next_employee_number(db):04d}",
            full_name=full_name, email=email, source="registered", created_at=datetime.utcnow(),
            age=profile.get("age"), gender=profile.get("gender"),
            department=profile["department"], job_role=profile["job_role"],
            job_level=profile.get("job_level"),
            education=profile.get("education"), education_field=profile.get("education_field"),
            total_working_years=profile.get("total_working_years", 0),
            years_at_company=profile.get("years_at_company", 0),
            skills="|".join(profile.get("skills", [])),
            projects="|".join(profile.get("projects", [])),
            availability_status=profile.get("availability_status", "available"),
            monthly_income=profile.get("monthly_income"),
        )
        db.add(emp)
        try:
            db.flush()
        except IntegrityError:
            db.rollback()
            continue
        emp.profile_document = build_profile_document(emp)
        db.commit()
        db.refresh(emp)
        return emp
    raise RuntimeError("Could not allocate an employee ID, please retry")


def refresh_profile_document(db: Session, emp: Employee):
    emp.profile_document = build_profile_document(emp)
    emp.last_updated = datetime.utcnow()
    db.commit()
    db.refresh(emp)


def init_db():
    Base.metadata.create_all(bind=engine)
    _migrate_schema()
    db = SessionLocal()
    try:
        _cleanup_legacy_users(db)
        _seed_employees(db)
        _bootstrap_hr(db)
    finally:
        db.close()
