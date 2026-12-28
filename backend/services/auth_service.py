"""
HRSeek Auth Service — JWT + email-verified accounts.
Two roles:  "hr"  (full access)   and   "employee"  (own profile + limited directory)
"""
import os, hmac, hashlib, secrets, logging, time, json
from datetime import datetime, timedelta
from typing import Optional
from jose import JWTError, jwt
from passlib.context import CryptContext
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session
from services.db_service import SessionLocal
from models.db_models import User, EmailVerification

logger = logging.getLogger(__name__)

SECRET_KEY = os.getenv("SECRET_KEY") or ""
if not SECRET_KEY or SECRET_KEY.startswith("hrseek-dev-secret"):
    SECRET_KEY = SECRET_KEY or secrets.token_urlsafe(48)
    logger.warning("⚠️  SECRET_KEY is not set to a private value — set a long random SECRET_KEY in .env "
                   "(logins will be invalidated on every restart until you do).")
ALGORITHM = os.getenv("ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "120"))

CODE_TTL_MINUTES = int(os.getenv("VERIFY_CODE_TTL_MINUTES", "15"))
CODE_MAX_ATTEMPTS = 5
RESEND_COOLDOWN_SECONDS = 60

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/token", auto_error=False)

ROLE_HR = "hr"
ROLE_EMPLOYEE = "employee"


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ─── Passwords ───────────────────────────────────────────────────────────────
def verify_password(plain: str, hashed: str) -> bool:
    try:
        return pwd_context.verify(plain, hashed)
    except Exception:
        return False


def get_password_hash(password: str) -> str:
    return pwd_context.hash(password)


# ─── Login throttling (per email, in-memory) ─────────────────────────────────
_failed: dict = {}
MAX_FAILS, WINDOW = 5, 15 * 60


def _recent_fails(email: str) -> list:
    now = time.time()
    _failed[email] = [t for t in _failed.get(email, []) if now - t < WINDOW]
    return _failed[email]


def is_locked_out(email: str) -> bool:
    return len(_recent_fails(email)) >= MAX_FAILS


def record_failure(email: str):
    _recent_fails(email).append(time.time())


def clear_failures(email: str):
    _failed.pop(email, None)


def get_user_by_email(db: Session, email: str) -> Optional[User]:
    return db.query(User).filter(User.email == email.strip().lower()).first()


def authenticate_user(db: Session, email: str, password: str) -> Optional[User]:
    user = get_user_by_email(db, email)
    if not user:
        pwd_context.hash(password)          # burn comparable time so timing doesn't reveal which emails exist
        return None
    if not verify_password(password, user.hashed_password):
        return None
    return user


# ─── JWT ─────────────────────────────────────────────────────────────────────
def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> Optional[User]:
    if not token:
        return None

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub")

        if not email:
            return None

        # Password-setup tokens must never grant normal application access.
        if payload.get("purpose") == "hr_employee_activation":
            return None

    except JWTError:
        return None

    user = db.query(User).filter(User.email == email).first()

    if user and (not user.is_active or not user.is_verified):
        return None

    # HR-created accounts remain blocked until their password is set.
    if user and user.pending_profile:
        try:
            pending = json.loads(user.pending_profile)
            if pending.get("_hr_created"):
                return None
        except (ValueError, TypeError):
            pass

    return user


def require_auth(current_user: Optional[User] = Depends(get_current_user)) -> User:
    if not current_user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Please log in",
                            headers={"WWW-Authenticate": "Bearer"})
    return current_user


def require_hr(current_user: User = Depends(require_auth)) -> User:
    if current_user.role != ROLE_HR:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="HR access required")
    return current_user


def require_employee(current_user: User = Depends(require_auth)) -> User:
    if current_user.role != ROLE_EMPLOYEE or not current_user.employee_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Employee account required")
    return current_user


# ─── Email verification codes ────────────────────────────────────────────────
def _hash_code(email: str, code: str) -> str:
    return hmac.new(SECRET_KEY.encode(), f"{email}:{code}".encode(), hashlib.sha256).hexdigest()


def seconds_until_resend(db: Session, email: str) -> int:
    last = (db.query(EmailVerification).filter(EmailVerification.email == email)
            .order_by(EmailVerification.created_at.desc()).first())
    if not last:
        return 0
    wait = RESEND_COOLDOWN_SECONDS - (datetime.utcnow() - last.created_at).total_seconds()
    return max(0, int(wait))


def issue_code(db: Session, email: str) -> str:
    """Create a fresh 6-digit code (invalidating any older ones) and return the plain code."""
    db.query(EmailVerification).filter(EmailVerification.email == email).delete()
    code = f"{secrets.randbelow(1_000_000):06d}"
    db.add(EmailVerification(email=email, code_hash=_hash_code(email, code),
                             expires_at=datetime.utcnow() + timedelta(minutes=CODE_TTL_MINUTES)))
    db.commit()
    return code


def check_code(db: Session, email: str, code: str) -> str:
    """Returns 'ok', 'invalid', 'expired' or 'locked'. A correct code is consumed."""
    rec = (db.query(EmailVerification).filter(EmailVerification.email == email)
           .order_by(EmailVerification.created_at.desc()).first())
    if not rec:
        return "expired"
    if rec.expires_at < datetime.utcnow():
        db.delete(rec); db.commit()
        return "expired"
    if rec.attempts >= CODE_MAX_ATTEMPTS:
        return "locked"
    if not hmac.compare_digest(rec.code_hash, _hash_code(email, (code or "").strip())):
        rec.attempts += 1
        db.commit()
        return "invalid"
    db.delete(rec); db.commit()
    return "ok"
