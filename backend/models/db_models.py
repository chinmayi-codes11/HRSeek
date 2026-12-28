"""
HRSeek ORM Models — SQLAlchemy
Gap 2 Fix: Persistent SQLite replaces flat JSON.
"""
from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime

Base = declarative_base()


class Employee(Base):
    __tablename__ = "employees"
    id = Column(Integer, primary_key=True, index=True)
    employee_id = Column(String, unique=True, index=True)
    # Identity — filled for employees who register themselves (NULL for the 1,470 seeded profiles)
    full_name = Column(String, nullable=True)
    email = Column(String, unique=True, index=True, nullable=True)
    phone = Column(String, nullable=True)
    source = Column(String, default="seed", index=True)   # "seed" | "registered"
    created_at = Column(DateTime, default=datetime.utcnow)
    age = Column(Integer)
    attrition = Column(String)
    business_travel = Column(String)
    daily_rate = Column(Integer)
    department = Column(String, index=True)
    distance_from_home = Column(Integer)
    education = Column(Integer)
    education_field = Column(String, index=True)
    environment_satisfaction = Column(Integer)
    gender = Column(String)
    hourly_rate = Column(Integer)
    job_involvement = Column(Integer)
    job_level = Column(Integer)
    job_role = Column(String, index=True)
    job_satisfaction = Column(Integer)
    marital_status = Column(String)
    monthly_income = Column(Integer)
    monthly_rate = Column(Integer)
    num_companies_worked = Column(Integer)
    over_time = Column(String)
    percent_salary_hike = Column(Integer)
    performance_rating = Column(Integer)
    relationship_satisfaction = Column(Integer)
    stock_option_level = Column(Integer)
    total_working_years = Column(Integer)
    training_times_last_year = Column(Integer)
    work_life_balance = Column(Integer)
    years_at_company = Column(Integer)
    years_in_current_role = Column(Integer)
    years_since_last_promotion = Column(Integer)
    years_with_curr_manager = Column(Integer)
    skills = Column(Text, default="")
    projects = Column(Text, default="")
    availability_status = Column(String, default="available")
    profile_document = Column(Text, default="")
    last_updated = Column(DateTime, default=datetime.utcnow)


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    email = Column(String, unique=True, index=True)
    hashed_password = Column(String)
    role = Column(String, default="employee")           # "hr" | "employee"
    full_name = Column(String, nullable=True)
    employee_id = Column(String, nullable=True, index=True)  # link to employees.employee_id
    is_active = Column(Boolean, default=True)
    is_verified = Column(Boolean, default=False)         # email ownership confirmed
    pending_profile = Column(Text, nullable=True)        # JSON profile, applied once email is verified
    last_login = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    queries = relationship("QueryLog", back_populates="user")


class EmailVerification(Base):
    """One-time codes used to prove the person owns the email address."""
    __tablename__ = "email_verifications"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, index=True)
    code_hash = Column(String)
    expires_at = Column(DateTime)
    attempts = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)


class QueryLog(Base):
    __tablename__ = "query_logs"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    query_text = Column(Text)
    response_text = Column(Text)
    retrieval_method = Column(String)
    num_results = Column(Integer)
    latency_ms = Column(Float)
    faithfulness_score = Column(Float, nullable=True)
    answer_relevance_score = Column(Float, nullable=True)
    session_id = Column(String, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    user = relationship("User", back_populates="queries")


class Job(Base):
    """Open positions HR publishes; employees can browse the published ones."""
    __tablename__ = "jobs"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False, index=True)
    department = Column(String, index=True)
    location = Column(String)
    employment_type = Column(String)                    # Full-time | Part-time | Contract | Internship
    description = Column(Text, nullable=False)
    required_skills = Column(Text)                      # "Excel|Power BI|Python"
    posted_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    is_published = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    expires_at = Column(DateTime, nullable=True)
    poster = relationship("User", foreign_keys=[posted_by])


class Message(Base):
    """HR <-> employee messages, optionally about a specific employee profile."""
    __tablename__ = "messages"
    id = Column(Integer, primary_key=True, index=True)
    sender_user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    recipient_user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    employee_id = Column(String, ForeignKey("employees.employee_id"), nullable=True, index=True)
    subject = Column(String, nullable=False)
    body = Column(Text, nullable=False)
    is_read = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    sender = relationship("User", foreign_keys=[sender_user_id])
    recipient = relationship("User", foreign_keys=[recipient_user_id])
