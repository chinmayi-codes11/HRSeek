"""
End-to-end check of registration → email code → login → role permissions.
Run from the backend folder:   pytest -q tests
Uses a throw-away SQLite file; the vector/graph indexing is stubbed so no models are downloaded.
"""
import os, sys, tempfile, importlib
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(scope="module")
def client():
    tmp = tempfile.mkdtemp()
    os.environ.update({
        "DATABASE_URL": f"sqlite:///{tmp}/test.db",
        "SECRET_KEY": "test-secret-key-test-secret-key-1234567890",
        "HR_SIGNUP_CODE": "INVITE-123",
        "BOOTSTRAP_HR_EMAIL": "boss@example.com",
        "BOOTSTRAP_HR_PASSWORD": "BossPass123",
        "APP_ENV": "development",
    })
    for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD"):
        os.environ.pop(k, None)
    for m in [m for m in sys.modules if m.split(".")[0] in ("services", "routers", "models", "main")]:
        del sys.modules[m]
    main = importlib.import_module("main")
    import routers.auth as auth_router, routers.employees as emp_router
    stub = lambda emp: None
    auth_router.sync_employee_everywhere = stub
    emp_router.sync_employee_everywhere = stub
    from services.db_service import init_db
    init_db()
    from fastapi.testclient import TestClient
    return TestClient(main.app)


PROFILE = {"department": "Information Technology", "job_role": "Backend Developer",
           "total_working_years": 4, "years_at_company": 1, "skills": ["Python", "Docker"],
           "projects": ["Cloud Migration"], "availability_status": "available"}


def login(client, email, pw):
    return client.post("/api/auth/token", data={"username": email, "password": pw})


def test_seeded_1470(client):
    r = login(client, "boss@example.com", "BossPass123")
    assert r.status_code == 200 and r.json()["role"] == "hr"
    h = {"Authorization": f"Bearer {r.json()['access_token']}"}
    stats = client.get("/api/employees/stats", headers=h).json()
    assert stats["seeded"] == 1470


def test_demo_accounts_gone(client):
    assert login(client, "admin", "admin123").status_code == 401


def test_employee_register_verify_login(client):
    reg = client.post("/api/auth/register/employee", json={
        "email": "Priya.Test@Gmail.com", "password": "Sup3rSecret", "full_name": "Priya Test", "profile": PROFILE})
    assert reg.status_code == 200, reg.text
    code = reg.json()["dev_code"]

    # cannot log in before verifying
    assert login(client, "priya.test@gmail.com", "Sup3rSecret").status_code == 403
    # wrong code rejected
    assert client.post("/api/auth/verify", json={"email": "priya.test@gmail.com", "code": "000000"}).status_code == 400
    ok = client.post("/api/auth/verify", json={"email": "priya.test@gmail.com", "code": code})
    assert ok.status_code == 200, ok.text
    assert ok.json()["employee_id"] == "EMP1471"      # continues after the 1,470 seeded employees

    assert login(client, "priya.test@gmail.com", "Sup3rSecret").status_code == 200
    assert login(client, "priya.test@gmail.com", "wrongpass1").status_code == 401


def test_employee_permissions(client):
    tok = login(client, "priya.test@gmail.com", "Sup3rSecret").json()["access_token"]
    h = {"Authorization": f"Bearer {tok}"}
    assert client.get("/api/employees/me", headers=h).json()["employee_id"] == "EMP1471"
    assert client.get("/api/analytics/overview", headers=h).status_code == 403
    assert client.get("/api/employees/", headers=h).status_code == 403
    assert client.get("/api/employees/EMP0001", headers=h).status_code == 403
    assert client.post("/api/chat/query", json={"query": "python"}, headers=h).status_code == 403
    d = client.get("/api/employees/directory", headers=h).json()["employees"][0]
    assert "monthly_income" not in d and "email" not in d
    upd = client.put("/api/employees/me", json={"skills": ["Python", "Kafka"], "availability_status": "on_project"}, headers=h)
    assert upd.status_code == 200 and "Kafka" in upd.json()["skills"]


def test_hr_sees_new_employee(client):
    tok = login(client, "boss@example.com", "BossPass123").json()["access_token"]
    h = {"Authorization": f"Bearer {tok}"}
    data = client.get("/api/employees/", params={"source": "registered"}, headers=h).json()
    assert data["total"] == 1 and data["employees"][0]["email"] == "priya.test@gmail.com"
    assert client.get("/api/analytics/overview", headers=h).json()["total_employees"] == 1471


def test_anonymous_blocked(client):
    assert client.get("/api/employees/").status_code == 401
    assert client.get("/api/analytics/overview").status_code == 401


def test_hr_signup_needs_code(client):
    base = {"email": "hr2@example.com", "password": "HrPass1234", "full_name": "Second HR"}
    assert client.post("/api/auth/register/hr", json={**base, "hr_code": "nope"}).status_code == 403
    assert client.post("/api/auth/register/hr", json={**base, "hr_code": "INVITE-123"}).status_code == 200


def test_duplicate_and_weak_password(client):
    assert client.post("/api/auth/register/employee", json={
        "email": "priya.test@gmail.com", "password": "Sup3rSecret", "full_name": "Dup", "profile": PROFILE}).status_code == 409
    assert client.post("/api/auth/register/employee", json={
        "email": "x@example.com", "password": "short", "full_name": "Xx", "profile": PROFILE}).status_code == 422


# ─── Jobs & messages ─────────────────────────────────────────────────────────
def _hdr(client, email, pw):
    return {"Authorization": f"Bearer {login(client, email, pw).json()['access_token']}"}


def test_jobs_hr_creates_employee_sees_only_published(client):
    hr, emp = _hdr(client, "boss@example.com", "BossPass123"), _hdr(client, "priya.test@gmail.com", "Sup3rSecret")
    body = {"title": "Data Analyst", "department": "Finance", "description": "Excel + SQL", "required_skills": ["Excel", "SQL", "excel"]}
    r = client.post("/api/jobs/", json=body, headers=hr)
    assert r.status_code == 201 and r.json()["required_skills"] == ["Excel", "SQL"]
    draft = client.post("/api/jobs/", json={**body, "title": "Hidden Draft", "is_published": False}, headers=hr).json()
    titles = [j["title"] for j in client.get("/api/jobs/", headers=emp).json()["jobs"]]
    assert "Data Analyst" in titles and "Hidden Draft" not in titles
    assert client.get(f"/api/jobs/{draft['id']}", headers=emp).status_code == 404
    assert client.post("/api/jobs/", json=body, headers=emp).status_code == 403
    assert client.delete(f"/api/jobs/{draft['id']}", headers=emp).status_code == 403
    assert client.delete(f"/api/jobs/{draft['id']}", headers=hr).status_code == 200


def test_messages_hr_to_employee_and_reply(client):
    hr, emp = _hdr(client, "boss@example.com", "BossPass123"), _hdr(client, "priya.test@gmail.com", "Sup3rSecret")
    # employees without an account cannot be messaged
    assert client.post("/api/messages/", json={"employee_id": "EMP0001", "subject": "Hi", "body": "x"}, headers=hr).status_code == 404
    sent = client.post("/api/messages/", json={"employee_id": "EMP1471", "subject": "New project", "body": "Interested?"}, headers=hr)
    assert sent.status_code == 201, sent.text
    assert client.get("/api/messages/unread-count", headers=emp).json()["unread"] == 1
    assert client.post("/api/messages/", json={"employee_id": "EMP1471", "subject": "x", "body": "y"}, headers=emp).status_code == 403
    mid = client.get("/api/messages/inbox", headers=emp).json()["messages"][0]["id"]
    assert client.get(f"/api/messages/{mid}", headers=emp).json()["is_read"] is True       # reading marks as read
    assert client.get("/api/messages/unread-count", headers=emp).json()["unread"] == 0
    rep = client.post(f"/api/messages/{mid}/reply", json={"body": "Yes, count me in"}, headers=emp)
    assert rep.status_code == 201 and rep.json()["subject"] == "Re: New project"
    assert client.get("/api/messages/inbox", headers=hr).json()["messages"][0]["body"] == "Yes, count me in"
    # a different user cannot read someone else's message
    other = client.post("/api/auth/register/employee", json={
        "email": "other@gmail.com", "password": "Sup3rSecret", "full_name": "Other Person", "profile": PROFILE}).json()["dev_code"]
    client.post("/api/auth/verify", json={"email": "other@gmail.com", "code": other})
    assert client.get(f"/api/messages/{mid}", headers=_hdr(client, "other@gmail.com", "Sup3rSecret")).status_code == 404
