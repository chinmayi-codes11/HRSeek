"""
HRSeek Email Service — sends OTP verification emails using Gmail SMTP.
"""

import os
import smtplib
import logging
from email.message import EmailMessage

logger = logging.getLogger(__name__)


def smtp_configured() -> bool:
    return bool(
        os.getenv("SMTP_HOST")
        and os.getenv("SMTP_USER")
        and os.getenv("SMTP_PASSWORD")
    )


def send_verification_code(to_email: str, code: str, minutes_valid: int) -> bool:
    """Send a verification code to the user's email address."""

    if not smtp_configured():
        raise RuntimeError("SMTP email service is not configured.")

    host = os.getenv("SMTP_HOST")
    port = int(os.getenv("SMTP_PORT", "587"))
    user = os.getenv("SMTP_USER")
    password = os.getenv("SMTP_PASSWORD")
    sender = os.getenv("SMTP_FROM", user)

    msg = EmailMessage()
    msg["Subject"] = "Your HRSeek verification code"
    msg["From"] = f"HRSeek <{sender}>"
    msg["To"] = to_email

    msg.set_content(
        f"Your HRSeek verification code is: {code}\\n\\n"
        f"It expires in {minutes_valid} minutes. "
        "If you did not sign up for HRSeek, ignore this email."
    )

    msg.add_alternative(
        f"""<div style="font-family:Arial,sans-serif;max-width:420px;margin:auto;padding:24px;
                        border:1px solid #e2e8f0;border-radius:12px">
              <h2 style="margin:0 0 8px;color:#0a0f1e">HRSeek</h2>
              <p>Use this code to verify your email address:</p>
              <div style="font-size:32px;letter-spacing:8px;font-weight:700;color:#08b5a3;
                          text-align:center;padding:16px 0">{code}</div>
              <p style="color:#64748b;font-size:13px">Expires in {minutes_valid} minutes.
                 If you didn't sign up, you can ignore this email.</p>
            </div>""",
        subtype="html",
    )

    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=20) as server:
                server.login(user, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=20) as server:
                server.starttls()
                server.login(user, password)
                server.send_message(msg)

        logger.info("Verification email successfully sent.")
        return True

    except Exception:
        logger.exception("HRSeek verification email delivery failed.")
        raise
