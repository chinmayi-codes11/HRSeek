"""Messages router — HR can message any employee who has an account; employees can reply.

HR accounts share one team inbox: an HR user sees messages addressed to them *and* messages addressed to
disabled legacy HR accounts (so replies to the old HR Manager account are not lost).
"""
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, field_validator
from sqlalchemy import or_
from sqlalchemy.orm import Session

from models.db_models import Message, User
from services.auth_service import get_db, require_auth, ROLE_HR

router = APIRouter()


class MessageIn(BaseModel):
    employee_id: str
    subject: str
    body: str

    @field_validator("subject", "body")
    @classmethod
    def _not_blank(cls, v):
        v = (v or "").strip()
        if not v:
            raise ValueError("This field is required")
        return v[:5000]


class ReplyIn(BaseModel):
    body: str

    @field_validator("body")
    @classmethod
    def _not_blank(cls, v):
        v = (v or "").strip()
        if not v:
            raise ValueError("Message cannot be empty")
        return v[:5000]


def _to_dict(m: Message) -> dict:
    return {
        "id": m.id, "employee_id": m.employee_id, "subject": m.subject, "body": m.body,
        "is_read": bool(m.is_read),
        "sender": (m.sender.full_name or m.sender.email) if m.sender else None,
        "sender_role": m.sender.role if m.sender else None,
        "recipient": (m.recipient.full_name or m.recipient.email) if m.recipient else None,
        "created_at": m.created_at.isoformat() if m.created_at else None,
    }


def _my_ids(user: User, db: Session) -> list:
    ids = [user.id]
    if user.role == ROLE_HR:
        ids += [uid for (uid,) in db.query(User.id).filter(User.role == ROLE_HR, User.is_active.is_(False)).all()]
    return ids


def _can_see(m: Message, user: User, db: Session) -> bool:
    ids = _my_ids(user, db)
    return m.recipient_user_id in ids or m.sender_user_id in ids


@router.get("/inbox")
async def inbox(unread_only: bool = False, user: User = Depends(require_auth), db: Session = Depends(get_db)):
    q = db.query(Message).filter(Message.recipient_user_id.in_(_my_ids(user, db)))
    if unread_only:
        q = q.filter(Message.is_read.is_(False))
    rows = q.order_by(Message.created_at.desc()).limit(200).all()
    return {"total": len(rows), "messages": [_to_dict(m) for m in rows]}


@router.get("/sent")
async def sent(user: User = Depends(require_auth), db: Session = Depends(get_db)):
    rows = (db.query(Message).filter(Message.sender_user_id.in_(_my_ids(user, db)))
            .order_by(Message.created_at.desc()).limit(200).all())
    return {"total": len(rows), "messages": [_to_dict(m) for m in rows]}


@router.get("/unread-count")
async def unread_count(user: User = Depends(require_auth), db: Session = Depends(get_db)):
    n = (db.query(Message).filter(Message.recipient_user_id.in_(_my_ids(user, db)), Message.is_read.is_(False)).count())
    return {"unread": n}


@router.get("/recipients")
async def message_recipients(user: User = Depends(require_auth), db: Session = Depends(get_db)):
    """List active, verified employee accounts available for private messaging."""
    q = db.query(User).filter(
        User.role == "employee",
        User.is_active.is_(True),
        User.is_verified.is_(True),
        User.employee_id.isnot(None)
    )
    if user.role != ROLE_HR:
        q = q.filter(User.id != user.id)

    rows = q.order_by(User.full_name.asc()).all()
    return {
        "total": len(rows),
        "employees": [
            {
                "employee_id": row.employee_id,
                "full_name": row.full_name or row.email,
                "email": row.email
            }
            for row in rows
        ]
    }


@router.post("/", status_code=201)
async def send_message(data: MessageIn, user: User = Depends(require_auth), db: Session = Depends(get_db)):
    """HR or an employee can start a private message to an active employee."""
    target = (
        db.query(User)
        .filter(
            User.employee_id == data.employee_id.strip().upper(),
            User.role == "employee",
            User.is_active.is_(True),
            User.is_verified.is_(True)
        )
        .first()
    )

    if not target:
        raise HTTPException(404, "That employee has no active account yet, so they cannot receive messages.")

    if user.id == target.id:
        raise HTTPException(400, "You cannot send a message to your own account.")

    if user.role != ROLE_HR and user.role != "employee":
        raise HTTPException(403, "You are not allowed to send messages.")

    m = Message(
        sender_user_id=user.id,
        recipient_user_id=target.id,
        employee_id=target.employee_id,
        subject=data.subject[:200],
        body=data.body
    )
    db.add(m)
    db.commit()
    db.refresh(m)
    return _to_dict(m)


@router.get("/{message_id}")
async def read_message(message_id: int, user: User = Depends(require_auth), db: Session = Depends(get_db)):
    m = db.query(Message).filter(Message.id == message_id).first()
    if not m or not _can_see(m, user, db):
        raise HTTPException(404, "Message not found")
    if m.recipient_user_id in _my_ids(user, db) and not m.is_read:
        m.is_read = True
        db.commit()
    return _to_dict(m)


@router.post("/{message_id}/reply", status_code=201)
async def reply(message_id: int, data: ReplyIn, user: User = Depends(require_auth), db: Session = Depends(get_db)):
    m = db.query(Message).filter(Message.id == message_id).first()
    if not m or not _can_see(m, user, db):
        raise HTTPException(404, "Message not found")
    other = m.sender_user_id if m.recipient_user_id in _my_ids(user, db) else m.recipient_user_id
    subject = m.subject if m.subject.lower().startswith("re:") else f"Re: {m.subject}"
    r = Message(sender_user_id=user.id, recipient_user_id=other, employee_id=m.employee_id,
                subject=subject[:200], body=data.body)
    db.add(r)
    db.commit()
    db.refresh(r)
    return _to_dict(r)
