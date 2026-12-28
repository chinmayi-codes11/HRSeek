# 🔍 HRSeek
### A Retrieval Augmented Generation Chatbot with Hybrid Search and Grounded Recommendations for Enterprise Talent Discovery

## What's new in v3 — real accounts & a live employee database

* **Two real roles instead of admin/viewer:** **HR** and **Employee**. Demo accounts with public passwords are gone (and are deleted automatically from older databases).
* **Real email accounts.** Anyone can sign up with their own Gmail (or any email). A 6-digit code is sent to the inbox and must be entered before the account works.
* **Real database.** All accounts and employees live in SQL — SQLite out of the box, **PostgreSQL** with Docker or one line in `.env`.
* **1,470 imported employees + unlimited new ones.** When an employee signs up and verifies their email, a new row (`EMP1471`, `EMP1472`, …) is written to the same `employees` table. HR sees it immediately, and it is searchable by the AI chat at once (ChromaDB + BM25 + knowledge graph are updated live — no restart).

| | HR | Employee |
|---|---|---|
| AI talent chat (RAG) | ✅ | ❌ |
| Analytics & evaluation | ✅ | ❌ |
| Full employee database (pay, performance, email) | ✅ | ❌ |
| Edit availability / performance / level of anyone | ✅ | ❌ |
| See registered accounts, export CSV | ✅ | ❌ |
| Post / publish / delete job openings | ✅ | ❌ (browse published jobs only) |
| Message employees (who have an account) and read replies | ✅ | ✅ reply & read inbox |
| Own profile: view & edit skills, projects, availability | — | ✅ |
| Company directory (name, role, skills — no pay/performance/email) | — | ✅ |

## Merged build — your real database is included

`backend/hrseek.db` is your `project_sep25.db` migrated to the v3 schema, so the app starts with:

* **1,470 employees (EMP0001–EMP1470)** exactly as in your database — names, emails, phone numbers, role, skills, projects, availability. Fields your database never had (age, gender, attrition, …) stay empty; nothing was invented. The search text (`profile_document`) was rebuilt with the v3 builder.
* **Your 2 employee logins** (Rahul Singh `EMP0003`, Neha Hegde `EMP0107`) with their existing passwords, already marked verified.
* **The job posting** ("Senior Data Analyst") and **all 6 messages**.
* The old demo accounts (`admin@`, `view@hrseek.ai`) are gone. `hr@hrseek.ai` had sent messages and posted the job, so it is kept **disabled** (nobody can log in as it) purely so that history survives; every HR user sees messages addressed to it.
* **You still need an HR login:** set `BOOTSTRAP_HR_EMAIL` / `BOOTSTRAP_HR_PASSWORD` in `.env` (the old HR password is not carried over).
* Phone numbers are visible to HR only (employee directory still hides contact details).
* The untouched original is in `backend/backups/project_sep25.original.db`.

The ChromaDB search index is not shipped — it is built from the database on first start (or `python repair.py`).

## Troubleshooting & repair

**Use Python 3.10, 3.11 or 3.12.** Python 3.13/3.14 cannot build the AI libraries (`pydantic-core`, `tokenizers`).
macOS: `brew install python@3.11`.

**Check what the backend actually loaded:** open http://localhost:8000/api/health — you should see
`employees_in_database: 1470` (plus any registered people), and `bm25_docs` equal to that number.

**Fewer than 1,470 employees, empty search, or chat finds nothing?** Run the repair tool (it never deletes anything):
```bash
cd backend
python repair.py
```
It restores any missing imported employees (EMP0001–EMP1470), rebuilds the profile text, and rebuilds the BM25 + ChromaDB + RAPTOR + graph indexes. HR can also press **🔧 Rebuild search index** in the sidebar (System status).
The same self-check now runs automatically on every backend start.

The database file is always `backend/hrseek.db` (and `backend/chroma_db/`) no matter which folder you start the server from.

## Quick start

```bash
cp .env.example .env      # then edit it (see below)
./start.sh                # Windows: start.bat
```
Backend → http://localhost:8000/docs · Frontend → http://localhost:8501
(First start takes a couple of minutes: it seeds 1,470 employees and builds the search index.)

### Minimum `.env` settings
| Variable | Why |
|---|---|
| `SECRET_KEY` | Signs login tokens. `python -c "import secrets; print(secrets.token_urlsafe(48))"` |
| `BOOTSTRAP_HR_EMAIL` / `BOOTSTRAP_HR_PASSWORD` | Creates your first HR login on startup |
| `HR_SIGNUP_CODE` | Invite code for HR sign-ups on the login screen (empty = HR sign-up disabled) |
| `SMTP_USER` / `SMTP_PASSWORD` | So verification codes reach real inboxes |

### Sending real emails from Gmail
1. Turn on **2-Step Verification** for the Gmail account that will *send* the codes.
2. Create an **App Password**: https://myaccount.google.com/apppasswords
3. In `.env`: `SMTP_HOST=smtp.gmail.com`, `SMTP_PORT=587`, `SMTP_USER=you@gmail.com`, `SMTP_PASSWORD=<16-char app password>`

Without SMTP the app runs in **dev mode**: the code is printed in the backend log and shown on screen. Set `APP_ENV=production` to turn that off.
Users can then register with *any* Gmail address — they only need to be able to read that inbox. (Optional: `ALLOWED_EMAIL_DOMAINS=gmail.com,yourcompany.com`.)

### Using PostgreSQL
* **Docker:** `docker compose up --build -d` starts Postgres, backend, frontend and Ollama together.
* **Without Docker:** set `DATABASE_URL=postgresql://user:pass@host:5432/hrseek` in `.env`.

Existing v2 SQLite databases are migrated in place (new columns are added; employees are kept).

## Sign-up & login flow
1. **Employee Sign-up tab** → name, email, password, department, role, experience, skills, projects, availability.
2. Code arrives by email → enter it → account **and** employee profile are created, and you are logged in.
3. **HR Sign-up tab** → needs `HR_SIGNUP_CODE`. (Or use the bootstrap HR login.)
4. Log in afterwards with email + password. Logins lock for 15 min after 5 wrong passwords.

## API summary
| Endpoint | Who |
|---|---|
| `POST /api/auth/register/employee`, `/register/hr`, `/verify`, `/resend`, `/token`; `GET /auth/me` | public / any |
| `GET /api/employees/taxonomy` | public (dropdown lists) |
| `GET/PUT /api/employees/me`, `GET /api/employees/directory` | employee / any logged-in |
| `GET /api/employees/`, `/stats`, `/users`, `/export.csv`, `GET/PUT /{id}` | HR |
| `POST /api/chat/query`, `/api/analytics/*` | HR |
| `GET /api/jobs/`, `GET /api/jobs/{id}` | any logged-in (employees see published, unexpired jobs only) |
| `POST /api/jobs/`, `PUT/DELETE /api/jobs/{id}` | HR |
| `GET /api/messages/inbox`, `/sent`, `/unread-count`, `GET /{id}`, `POST /{id}/reply` | any logged-in |
| `POST /api/messages/` (HR → employee by `employee_id`) | HR |

## Tests
```bash
cd backend && pytest -q tests      # registration → code → login → permissions
```

## Notes
* `frontend/index.html` is a static preview page; **`frontend/app.py` (Streamlit) is the real application.**
* Passwords are bcrypt-hashed; verification codes are stored hashed, expire after 15 min and allow 5 tries.
* Employee-entered text is HTML-escaped before display; CSV export neutralises spreadsheet formulas.

## Research Paper
Klesel & Wittmann (2025). Retrieval-Augmented Generation (RAG). Business & Information Systems Engineering, 67, 551-561. Springer. DOI: 10.1007/s12599-025-00945-3

## 8 Gaps Addressed
Gap 1: BM25 + Dense + RRF + Cross-Encoder · Gap 2: SQL DB + ChromaDB · Gap 3: Source grounding · Gap 4: RAPTOR chunking · Gap 5: Llama 3.1 / Mistral 7B · Gap 6: RAGAS evaluation · Gap 7: NetworkX GraphRAG · Gap 8: Email-verified JWT login with HR / Employee roles
