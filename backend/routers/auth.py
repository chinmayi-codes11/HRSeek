"""Auth router — real accounts for HR and Employees, with email verification."""
import os, json, hmac, logging
from datetime import datetime, timedelta
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from jose import JWTError

from services.auth_service import (
    authenticate_user, create_access_token, get_db, get_password_hash, require_auth,
    get_user_by_email, is_locked_out, record_failure, clear_failures,
    issue_code, check_code, seconds_until_resend, CODE_TTL_MINUTES,
    ROLE_HR, ROLE_EMPLOYEE, require_hr, SECRET_KEY, ALGORITHM, jwt
)
from services.db_service import create_registered_employee
from services.email_service import send_verification_code
from services.sync_service import sync_employee_everywhere
from models.db_models import User, Employee
from models.schemas import (
    Token, UserOut, RegisterEmployee, RegisterHR,
    VerifyEmail, ResendCode, HRCreateEmployee, SetEmployeePassword
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _check_domain(email: str):
    allowed = [d.strip().lower() for d in os.getenv("ALLOWED_EMAIL_DOMAINS", "").split(",") if d.strip()]
    if allowed and email.split("@")[-1] not in allowed:
        raise HTTPException(400, f"Registration is limited to these email domains: {', '.join(allowed)}")


def _send_code(db: Session, email: str) -> dict:
    code = issue_code(db, email)

    try:
        sent = send_verification_code(email, code, CODE_TTL_MINUTES)
    except Exception:
        raise HTTPException(
            502,
            "We could not send the verification email. Check the email service configuration and try again."
        )

    if not sent:
        raise HTTPException(502, "Verification email could not be sent.")

    return {
        "message": "Verification code sent to your email. Check your inbox and spam folder.",
        "email": email,
        "email_sent": True
    }


def _token_for(user: User) -> Token:
    token = create_access_token({"sub": user.email, "role": user.role})
    return Token(access_token=token, token_type="bearer", role=user.role, username=user.email,
                 email=user.email, full_name=user.full_name, employee_id=user.employee_id)


def _upsert_pending_user(db: Session, *, email, password, full_name, role, profile_json=None) -> User:
    existing = get_user_by_email(db, email)
    if existing and existing.is_verified:
        raise HTTPException(409, "An account with this email already exists. Please log in.")
    wait = seconds_until_resend(db, email) if existing else 0
    if wait:
        raise HTTPException(429, f"A code was just sent. Please wait {wait}s before requesting another.")
    if existing:        # unverified earlier attempt → overwrite with the newest details
        existing.hashed_password = get_password_hash(password)
        existing.full_name, existing.role, existing.pending_profile = full_name, role, profile_json
        user = existing
    else:
        user = User(username=email, email=email, hashed_password=get_password_hash(password),
                    full_name=full_name, role=role, is_active=True, is_verified=False,
                    pending_profile=profile_json)
        db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "An account with this email already exists.")
    db.refresh(user)
    return user

@router.post("/hr/create-employee")
async def hr_create_employee(
    data: HRCreateEmployee,
    db: Session = Depends(get_db),
    current_hr: User = Depends(require_hr)
):
    email = data.email.strip().lower()

    if get_user_by_email(db, email):
        raise HTTPException(409, "An account with this email already exists.")

    if db.query(Employee).filter(Employee.email == email).first():
        raise HTTPException(409, "An employee profile with this email already exists.")

    profile = data.profile.model_dump()
    profile["_hr_created"] = True
    profile["phone"] = data.phone

    # Random temporary password: HR never receives or sets the employee password.
    temporary_password = hmac.new(
        SECRET_KEY.encode(),
        f"hr-created:{email}:{datetime.utcnow().isoformat()}".encode(),
        digestmod="sha256"
    ).hexdigest()[:32] + "A1!"

    user = User(
        username=email,
        email=email,
        hashed_password=get_password_hash(temporary_password),
        full_name=data.full_name,
        role=ROLE_EMPLOYEE,
        is_active=True,
        is_verified=False,
        pending_profile=json.dumps(profile)
    )

    db.add(user)

    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "An account with this email already exists.")

    return _send_code(db, email)

@router.post("/register/employee")
async def register_employee(data: RegisterEmployee, db: Session = Depends(get_db)):
    _check_domain(data.email)
    if db.query(Employee).filter(Employee.email == data.email).first():
        raise HTTPException(409, "An employee profile with this email already exists.")
    _upsert_pending_user(db, email=data.email, password=data.password, full_name=data.full_name,
                         role=ROLE_EMPLOYEE, profile_json=data.profile.model_dump_json())
    return _send_code(db, data.email)


@router.post("/register/hr")
async def register_hr(data: RegisterHR, db: Session = Depends(get_db)):
    expected = os.getenv("HR_SIGNUP_CODE", "")
    if not expected:
        raise HTTPException(403, "HR self-registration is disabled. Ask an existing HR admin or the system owner.")
    if not hmac.compare_digest(expected.encode(), data.hr_code.encode()):
        raise HTTPException(403, "Invalid HR invite code.")
    _check_domain(data.email)
    _upsert_pending_user(db, email=data.email, password=data.password, full_name=data.full_name, role=ROLE_HR)
    return _send_code(db, data.email)

def _is_hr_created(user: User) -> bool:
    try:
        pending = json.loads(user.pending_profile or "{}")
        return bool(pending.get("_hr_created"))
    except (ValueError, TypeError):
        return False


@router.post("/hr-created/verify")
async def verify_hr_created_employee(
    data: VerifyEmail,
    db: Session = Depends(get_db)
):
    user = get_user_by_email(db, data.email)

    if not user or user.role != ROLE_EMPLOYEE or not _is_hr_created(user):
        raise HTTPException(400, "Invalid or expired activation request.")

    if user.is_verified:
        raise HTTPException(400, "Email already verified. Please set your password.")

    result = check_code(db, data.email, data.code)

    if result == "locked":
        raise HTTPException(429, "Too many wrong attempts. Request a new code.")
    if result == "expired":
        raise HTTPException(400, "Code expired. Request a new code.")
    if result != "ok":
        raise HTTPException(400, "Incorrect verification code.")

    try:
        profile = json.loads(user.pending_profile or "{}")
        phone = profile.pop("phone", None)
        profile.pop("_hr_created", None)

        emp = create_registered_employee(
            db,
            email=user.email,
            full_name=user.full_name or "",
            profile=profile
        )

        if phone:
            emp.phone = phone
            db.commit()

        user.employee_id = emp.employee_id
        user.is_verified = True
        user.pending_profile = json.dumps({
            "_hr_created": True,
            "_password_setup_required": True
        })
        db.commit()
        db.refresh(user)

        sync_employee_everywhere(emp)

    except Exception as e:
        db.rollback()
        logger.error("HR-created employee activation failed: %s", e)
        raise HTTPException(500, "Could not activate employee profile. Please contact HR.")

    activation_token = create_access_token(
        {
            "sub": user.email,
            "role": ROLE_EMPLOYEE,
            "purpose": "hr_employee_activation"
        },
        expires_delta=timedelta(minutes=15)
    )

    return {
        "message": "Email verified. Please create your password.",
        "requires_password_setup": True,
        "activation_token": activation_token,
        "email": user.email,
        "full_name": user.full_name,
        "employee_id": user.employee_id
    }


@router.post("/hr-created/set-password", response_model=Token)
async def set_hr_created_employee_password(
    data: SetEmployeePassword,
    db: Session = Depends(get_db)
):
    try:
        payload = jwt.decode(
            data.activation_token,
            SECRET_KEY,
            algorithms=[ALGORITHM]
        )
    except JWTError:
        raise HTTPException(401, "Activation session expired. Verify your email again.")

    if payload.get("purpose") != "hr_employee_activation":
        raise HTTPException(401, "Invalid activation token.")

    email = payload.get("sub")
    user = get_user_by_email(db, email) if email else None

    if not user or not user.is_verified or not _is_hr_created(user):
        raise HTTPException(400, "This account is not awaiting password setup.")

    user.hashed_password = get_password_hash(data.password)
    user.pending_profile = None
    user.is_active = True
    user.last_login = datetime.utcnow()
    db.commit()
    db.refresh(user)

    return _token_for(user)

@router.post("/verify", response_model=Token)
async def verify_email(data: VerifyEmail, db: Session = Depends(get_db)):
    user = get_user_by_email(db, data.email)

    if not user:
        raise HTTPException(400, "Invalid or expired code.")

    if _is_hr_created(user):
        raise HTTPException(403, "HR-created employees must use the HR activation verification process.")

    if user.is_verified:
        raise HTTPException(400, "This email is already verified. Please log in.")

    result = check_code(db, data.email, data.code)
    if result == "locked":
        raise HTTPException(429, "Too many wrong attempts. Request a new code.")
    if result == "expired":
        raise HTTPException(400, "Code expired. Request a new one.")
    if result != "ok":
        raise HTTPException(400, "Incorrect code.")

    emp = None
    if user.role == ROLE_EMPLOYEE:
        try:
            profile = json.loads(user.pending_profile or "{}")
            emp = create_registered_employee(
                db,
                email=user.email,
                full_name=user.full_name or "",
                profile=profile
            )
        except Exception as e:
            db.rollback()
            logger.error(f"Employee creation failed for {user.email}: {e}")
            raise HTTPException(500, "Could not create your employee profile. Please try again.")

        user.employee_id = emp.employee_id
        user.pending_profile = None

    user.is_verified = True
    user.last_login = datetime.utcnow()
    db.commit()
    db.refresh(user)

    if emp is not None:
        sync_employee_everywhere(emp)

    return _token_for(user)


@router.post("/resend")
async def resend_code(data: ResendCode, db: Session = Depends(get_db)):
    user = get_user_by_email(db, data.email)
    generic = {"message": "If that email has a pending registration, a new code has been sent.",
               "email": data.email, "email_sent": True}
    if not user or user.is_verified:
        return generic
    wait = seconds_until_resend(db, data.email)
    if wait:
        raise HTTPException(429, f"Please wait {wait}s before requesting another code.")
    return _send_code(db, data.email)


@router.post("/token", response_model=Token)
async def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    email = form_data.username.strip().lower()
    if is_locked_out(email):
        raise HTTPException(429, "Too many failed attempts. Try again in 15 minutes.")
    user = authenticate_user(db, email, form_data.password)
    if not user:
        record_failure(email)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect email or password")
    if not user.is_verified:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Email not verified. Enter the code we sent you.")
    if _is_hr_created(user):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "Please complete your employee password setup before logging in."
        )
    if not user.is_active:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This account has been disabled.")
    clear_failures(email)
    user.last_login = datetime.utcnow()
    db.commit()
    return _token_for(user)


@router.get("/me", response_model=UserOut)
async def get_me(current_user: User = Depends(require_auth)):
    return current_user
