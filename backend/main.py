from datetime import date, datetime, timedelta
from io import StringIO
import base64
from pathlib import Path
import hashlib
import json
import os
import secrets
import sqlite3
from typing import Annotated
from urllib.parse import urlencode, parse_qs, urlparse
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import Cookie, Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIST = BASE_DIR.parent / "FinPilot" / "frontend" / "dist"
load_dotenv(BASE_DIR / ".env")
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(BASE_DIR / "finpilot.db")))
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173")
OAUTH_REDIRECT_BASE = os.getenv("OAUTH_REDIRECT_BASE", "http://localhost:8000")
PLAID_ENV = os.getenv("PLAID_ENV", "sandbox")
PLAID_CLIENT_ID = os.getenv("PLAID_CLIENT_ID")
PLAID_SECRET = os.getenv("PLAID_SECRET")
PLAID_BASE_URL = {"sandbox": "https://sandbox.plaid.com", "production": "https://production.plaid.com"}.get(PLAID_ENV, "https://sandbox.plaid.com")
OAUTH_STATES: dict[str, str] = {}
CATEGORIES = ["Food", "Shopping", "Transport", "Education", "Healthcare", "Entertainment", "Bills", "Salary", "Investments", "Other"]

app = FastAPI(title="FinPilot API", description="Personal Finance and Budgeting Assistant", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def connection() -> sqlite3.Connection:
    db = sqlite3.connect(DATABASE_PATH)
    db.row_factory = sqlite3.Row
    return db


def init_db() -> None:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with connection() as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                google_subject TEXT UNIQUE,
                display_name TEXT,
                created_at TEXT NOT NULL
            )"""
        )
        for statement in (
            "ALTER TABLE users ADD COLUMN google_subject TEXT",
            "ALTER TABLE users ADD COLUMN display_name TEXT",
        ):
            try:
                db.execute(statement)
            except sqlite3.OperationalError:
                pass
        db.execute(
            """CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )"""
        )
        db.execute(
            """CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                description TEXT NOT NULL,
                category TEXT NOT NULL,
                amount REAL NOT NULL,
                type TEXT NOT NULL CHECK(type IN ('income', 'expense')),
                plaid_transaction_id TEXT,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )"""
        )
        try:
            db.execute("ALTER TABLE transactions ADD COLUMN plaid_transaction_id TEXT")
        except sqlite3.OperationalError:
            pass
        db.execute(
            """CREATE TABLE IF NOT EXISTS plaid_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL UNIQUE,
                item_id TEXT NOT NULL,
                access_token TEXT NOT NULL,
                cursor TEXT,
                institution_name TEXT,
                connected_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )"""
        )
        user = db.execute("SELECT id FROM users WHERE email = ?", ("demo@finpilot.local",)).fetchone()
        if not user:
            salt = secrets.token_hex(16)
            db.execute(
                "INSERT INTO users (email, password_hash, salt, created_at) VALUES (?, ?, ?, ?)",
                ("demo@finpilot.local", hash_password("demo1234", salt), salt, datetime.utcnow().isoformat()),
            )
            user_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]
            for item in DEMO_TRANSACTIONS:
                db.execute(
                    "INSERT INTO transactions (user_id, date, description, category, amount, type) VALUES (?, ?, ?, ?, ?, ?)",
                    (user_id, item["date"], item["description"], item["category"], item["amount"], item["type"]),
                )


def hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 120_000).hex()


def get_demo_user() -> int:
    with connection() as db:
        user = db.execute("SELECT id FROM users WHERE email = ?", ("demo@finpilot.local",)).fetchone()
    if not user:
        raise HTTPException(status_code=500, detail="Demo user is not initialized")
    return int(user["id"])


def session_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    with connection() as db:
        db.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
            (session_hash(token), user_id, (datetime.utcnow() + timedelta(days=30)).isoformat(), datetime.utcnow().isoformat()),
        )
    return token


def get_current_user(finpilot_session: str | None = Cookie(default=None)) -> int:
    if not finpilot_session:
        raise HTTPException(status_code=401, detail="Sign in required")
    with connection() as db:
        row = db.execute(
            "SELECT user_id FROM sessions WHERE token_hash = ? AND expires_at > ?",
            (session_hash(finpilot_session), datetime.utcnow().isoformat()),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="Session expired. Please sign in again.")
    return int(row["user_id"])


def oauth_config(provider: str) -> tuple[str | None, str | None]:
    load_dotenv(BASE_DIR / ".env", override=True)
    prefix = provider.upper()
    return os.getenv(f"{prefix}_CLIENT_ID"), os.getenv(f"{prefix}_CLIENT_SECRET")


def provider_request(url: str, data: dict | None = None, headers: dict | None = None) -> dict:
    encoded = urlencode(data).encode() if data else None
    request = Request(url, data=encoded, headers=headers or {}, method="POST" if data else "GET")
    try:
        with urlopen(request, timeout=10) as response:
            return json.loads(response.read().decode())
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"OAuth provider request failed: {error}") from error


def plaid_request(path: str, payload: dict) -> dict:
    client_id, secret, base_url = plaid_settings()
    if not client_id or not secret:
        raise HTTPException(status_code=503, detail="Plaid is not configured. Add PLAID_CLIENT_ID and PLAID_SECRET to backend/.env")
    request = Request(
        f"{base_url}{path}",
        data=json.dumps({"client_id": client_id, "secret": secret, **payload}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=15) as response:
            return json.loads(response.read().decode())
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Plaid request failed: {error}") from error


def plaid_settings() -> tuple[str | None, str | None, str]:
    load_dotenv(BASE_DIR / ".env", override=True)
    environment = os.getenv("PLAID_ENV", "sandbox")
    base_url = {"sandbox": "https://sandbox.plaid.com", "production": "https://production.plaid.com"}.get(environment, "https://sandbox.plaid.com")
    return os.getenv("PLAID_CLIENT_ID"), os.getenv("PLAID_SECRET"), base_url


def oauth_error(message: str) -> HTMLResponse:
    safe_message = message.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    return HTMLResponse(
        f"<h2>FinPilot sign-in could not be completed</h2><p>{safe_message}</p>"
        f'<p><a href="{FRONTEND_URL}">Return to FinPilot</a></p>',
        status_code=400,
    )


@app.get("/api/auth/{provider}/start")
def oauth_start(provider: str):
    provider = provider.lower()
    if provider != "google":
        raise HTTPException(status_code=404, detail="Unsupported OAuth provider")
    client_id, client_secret = oauth_config(provider)
    if not client_id or not client_secret:
        return oauth_error(f"{provider.title()} OAuth is not configured. Set {provider.upper()}_CLIENT_ID and {provider.upper()}_CLIENT_SECRET.")
    state = secrets.token_urlsafe(32)
    OAUTH_STATES[state] = provider
    callback = f"{OAUTH_REDIRECT_BASE}/api/auth/{provider}/callback"
    if provider == "google":
        params = {"client_id": client_id, "redirect_uri": callback, "response_type": "code", "scope": "openid email profile", "state": state, "access_type": "online"}
        auth_url = "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(params)
    auth_url = "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(
        {"client_id": client_id, "redirect_uri": callback, "response_type": "code", "scope": "openid email profile", "state": state, "access_type": "online"}
    )
    return RedirectResponse(auth_url)


@app.get("/api/auth/{provider}/callback")
def oauth_callback(provider: str, code: str | None = None, state: str | None = None, error: str | None = None):
    provider = provider.lower()
    if error:
        return oauth_error(f"{provider.title()} returned: {error}")
    if provider != "google" or not code or not state or OAUTH_STATES.pop(state, None) != provider:
        return oauth_error("The OAuth callback was invalid or expired. Please try again.")
    client_id, client_secret = oauth_config(provider)
    callback = f"{OAUTH_REDIRECT_BASE}/api/auth/{provider}/callback"
    if provider == "google":
        token = provider_request("https://oauth2.googleapis.com/token", {"client_id": client_id, "client_secret": client_secret, "code": code, "redirect_uri": callback, "grant_type": "authorization_code"})
        profile = provider_request(
            "https://openidconnect.googleapis.com/v1/userinfo",
            headers={"Authorization": "Bearer " + token.get("access_token", "")},
        )
        email = profile.get("email")
    email = profile.get("email")
    if not email:
        return oauth_error("The provider did not return a verified email address.")
    user_id = ensure_oauth_user(email, profile.get("sub"), profile.get("name"))
    session = create_session(user_id)
    response = RedirectResponse(f"{FRONTEND_URL}/?oauth=success&provider={provider}")
    response.set_cookie("finpilot_session", session, httponly=True, samesite="lax", secure=False, max_age=60 * 60 * 24 * 30)
    return response


def ensure_oauth_user(email: str, google_subject: str | None = None, display_name: str | None = None) -> int:
    with connection() as db:
        existing = db.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            db.execute(
                "UPDATE users SET google_subject = COALESCE(?, google_subject), display_name = COALESCE(?, display_name) WHERE id = ?",
                (google_subject, display_name, existing["id"]),
            )
            return int(existing["id"])
        salt = secrets.token_hex(16)
        db.execute(
            "INSERT INTO users (email, password_hash, salt, google_subject, display_name, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (email, hash_password(secrets.token_urlsafe(32), salt), salt, google_subject, display_name, datetime.utcnow().isoformat()),
        )
        return int(db.execute("SELECT last_insert_rowid()").fetchone()[0])


class DemoLogin(BaseModel):
    email: str
    password: str


@app.post("/api/auth/demo")
def demo_login(payload: DemoLogin):
    with connection() as db:
        user = db.execute("SELECT id, password_hash, salt FROM users WHERE email = ?", (payload.email.strip().lower(),)).fetchone()
    if not user or hash_password(payload.password, user["salt"]) != user["password_hash"]:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    response = JSONResponse({"authenticated": True})
    response.set_cookie("finpilot_session", create_session(int(user["id"])), httponly=True, samesite="lax", secure=False, max_age=60 * 60 * 24 * 30)
    return response


@app.get("/api/auth/me")
def auth_me(user_id: int = Depends(get_current_user)) -> dict:
    with connection() as db:
        user = db.execute("SELECT email, display_name FROM users WHERE id = ?", (user_id,)).fetchone()
    return {"authenticated": True, "email": user["email"], "name": user["display_name"]}


@app.post("/api/auth/logout")
def auth_logout(finpilot_session: str | None = Cookie(default=None)):
    if finpilot_session:
        with connection() as db:
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (session_hash(finpilot_session),))
    response = JSONResponse({"authenticated": False})
    response.delete_cookie("finpilot_session")
    return response


def categorize_transactions(descriptions: list[str]) -> list[str]:
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("classifier", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    model.fit(TRAINING_DESCRIPTIONS, TRAINING_LABELS)
    return model.predict(descriptions).tolist()


@app.on_event("startup")
def startup() -> None:
    init_db()


@app.get("/", response_model=None)
def home() -> dict[str, str] | FileResponse:
    index = FRONTEND_DIST / "index.html"
    if index.is_file():
        return FileResponse(index)
    return {"message": "Welcome to FinPilot API", "status": "running"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy", "ml": "ready", "database": str(DATABASE_PATH.name)}


@app.get("/api/transactions")
def list_transactions(user_id: int = Depends(get_current_user)) -> list[dict]:
    with connection() as db:
        rows = db.execute(
            "SELECT id, date, description, category, amount, type FROM transactions WHERE user_id = ? ORDER BY date DESC, id DESC",
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


class CategoryUpdate(BaseModel):
    category: str = Field(pattern="^(Food|Shopping|Transport|Education|Healthcare|Entertainment|Bills|Salary|Investments|Other)$")


@app.patch("/api/transactions/{transaction_id}")
def update_transaction(transaction_id: int, payload: CategoryUpdate, user_id: int = Depends(get_current_user)) -> dict:
    with connection() as db:
        result = db.execute(
            "UPDATE transactions SET category = ? WHERE id = ? AND user_id = ?",
            (payload.category, transaction_id, user_id),
        )
        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail="Transaction not found")
        row = db.execute("SELECT id, date, description, category, amount, type FROM transactions WHERE id = ?", (transaction_id,)).fetchone()
    return dict(row)


@app.post("/api/transactions/import")
async def import_transactions(file: Annotated[UploadFile, File(...)], user_id: int = Depends(get_current_user)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a CSV file")
    content = (await file.read()).decode("utf-8-sig")
    frame = pd.read_csv(StringIO(content))
    normalized = {str(column).strip().lower(): column for column in frame.columns}
    required = {"date", "description", "amount"}
    if not required.issubset(normalized):
        raise HTTPException(status_code=400, detail="CSV needs date, description, and amount columns")
    descriptions = frame[normalized["description"]].fillna("").astype(str).tolist()
    predicted_categories = categorize_transactions(descriptions)
    imported = []
    with connection() as db:
        for index, row in frame.iterrows():
            description = str(row[normalized["description"]]).strip()
            amount = abs(float(row[normalized["amount"]]))
            transaction_type = "expense"
            if "type" in normalized:
                transaction_type = "income" if str(row[normalized["type"]]).lower().strip() in {"income", "credit", "deposit"} else "expense"
            elif float(row[normalized["amount"]]) < 0:
                transaction_type = "income"
            item = (user_id, str(row[normalized["date"]])[:10], description, predicted_categories[index], amount, transaction_type)
            db.execute("INSERT INTO transactions (user_id, date, description, category, amount, type) VALUES (?, ?, ?, ?, ?, ?)", item)
            imported.append({"date": item[1], "description": description, "category": item[3], "amount": amount, "type": transaction_type})
    return {"imported": len(imported), "transactions": imported, "categorizer": "TF-IDF + LogisticRegression"}


@app.get("/api/forecast")
def forecast(user_id: int = Depends(get_current_user)) -> dict:
    with connection() as db:
        rows = db.execute(
            "SELECT substr(date, 1, 7) AS month, type, SUM(amount) AS total FROM transactions WHERE user_id = ? GROUP BY month, type ORDER BY month",
            (user_id,),
        ).fetchall()
    frame = pd.DataFrame([dict(row) for row in rows])
    if frame.empty:
        raise HTTPException(status_code=404, detail="Not enough transaction history for a forecast")
    monthly = frame.pivot(index="month", columns="type", values="total").fillna(0).reset_index()
    monthly["period"] = np.arange(len(monthly))
    predictions = []
    for kind in ("income", "expense"):
        values = monthly.get(kind, pd.Series([0] * len(monthly))).to_numpy()
        if len(values) < 2:
            predicted = [float(values[-1])] * 3
        else:
            coefficient = np.polyfit(monthly["period"], values, 1)
            predicted = np.polyval(coefficient, np.arange(len(values), len(values) + 3)).clip(min=0).tolist()
        predictions.append((kind, predicted))
    return {
        "historical": monthly.drop(columns=["period"]).to_dict("records"),
        "forecast": [
            {"month_offset": offset + 1, "income": round(predictions[0][1][offset], 2), "expense": round(predictions[1][1][offset], 2)}
            for offset in range(3)
        ],
        "model": "linear trend over monthly aggregates",
        "disclaimer": "Simulated estimate based on available transaction history; not financial advice.",
    }


class PlaidPublicToken(BaseModel):
    public_token: str = Field(min_length=10)
    institution_name: str | None = Field(default=None, max_length=120)


@app.get("/api/bank/status")
def bank_status(user_id: int = Depends(get_current_user)) -> dict:
    client_id, secret, _ = plaid_settings()
    with connection() as db:
        item = db.execute(
            "SELECT institution_name, connected_at FROM plaid_items WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    return {
        "configured": bool(client_id and secret),
        "connected": item is not None,
        "institution_name": item["institution_name"] if item else None,
        "connected_at": item["connected_at"] if item else None,
        "mode": os.getenv("PLAID_ENV", "sandbox"),
        "read_only": True,
    }


@app.post("/api/bank/link-token")
def create_bank_link_token(user_id: int = Depends(get_current_user)) -> dict:
    response = plaid_request(
        "/link/token/create",
        {
            "user": {"client_user_id": str(user_id)},
            "client_name": "FinPilot",
            "products": ["transactions"],
            "country_codes": ["US"],
            "language": "en",
        },
    )
    return {"link_token": response["link_token"], "expiration": response.get("expiration"), "read_only": True}


@app.post("/api/bank/exchange")
def exchange_bank_public_token(payload: PlaidPublicToken, user_id: int = Depends(get_current_user)) -> dict:
    response = plaid_request("/item/public_token/exchange", {"public_token": payload.public_token})
    with connection() as db:
        db.execute(
            """INSERT INTO plaid_items (user_id, item_id, access_token, cursor, institution_name, connected_at)
               VALUES (?, ?, ?, NULL, ?, ?)
               ON CONFLICT(user_id) DO UPDATE SET item_id = excluded.item_id,
               access_token = excluded.access_token, cursor = NULL,
               institution_name = excluded.institution_name, connected_at = excluded.connected_at""",
            (user_id, response["item_id"], response["access_token"], payload.institution_name or "Connected bank", datetime.utcnow().isoformat()),
        )
    return {"connected": True, "synced": sync_bank_transactions(user_id), "read_only": True}


@app.post("/api/bank/sync")
def sync_bank(user_id: int = Depends(get_current_user)) -> dict:
    return {"synced": sync_bank_transactions(user_id), "read_only": True}


def sync_bank_transactions(user_id: int) -> int:
    with connection() as db:
        item = db.execute("SELECT id, access_token, cursor FROM plaid_items WHERE user_id = ?", (user_id,)).fetchone()
    if not item:
        raise HTTPException(status_code=404, detail="No bank account is connected")
    cursor = item["cursor"]
    added = 0
    while True:
        payload = {"access_token": item["access_token"]}
        if cursor:
            payload["cursor"] = cursor
        response = plaid_request("/transactions/sync", payload)
        with connection() as db:
            for transaction in response.get("added", []):
                transaction_id = transaction.get("transaction_id")
                if db.execute("SELECT 1 FROM transactions WHERE plaid_transaction_id = ?", (transaction_id,)).fetchone():
                    continue
                transaction_type = "income" if transaction.get("personal_finance_category", {}).get("primary") == "INCOME" else "expense"
                db.execute(
                    """INSERT INTO transactions (user_id, date, description, category, amount, type, plaid_transaction_id)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        user_id,
                        transaction.get("date", date.today().isoformat()),
                        transaction.get("merchant_name") or transaction.get("name") or "Bank transaction",
                        map_plaid_category(transaction),
                        abs(float(transaction.get("amount", 0))),
                        transaction_type,
                        transaction_id,
                    ),
                )
                added += 1
            db.execute("UPDATE plaid_items SET cursor = ? WHERE id = ?", (response.get("next_cursor"), item["id"]))
        cursor = response.get("next_cursor")
        if not response.get("has_more"):
            break
    return added


def map_plaid_category(transaction: dict) -> str:
    primary = transaction.get("personal_finance_category", {}).get("primary", "")
    mapping = {
        "FOOD_AND_DRINK": "Food",
        "GENERAL_MERCHANDISE": "Shopping",
        "TRANSPORTATION": "Transport",
        "EDUCATION": "Education",
        "MEDICAL": "Healthcare",
        "ENTERTAINMENT": "Entertainment",
        "RENT_AND_UTILITIES": "Bills",
        "LOAN_PAYMENTS": "Bills",
        "TRAVEL": "Transport",
        "INCOME": "Salary",
    }
    return mapping.get(primary, "Other")


if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")


DEMO_TRANSACTIONS = [
    {"date": "2025-06-07", "description": "Monthly salary", "category": "Salary", "amount": 85000, "type": "income"},
    {"date": "2025-06-06", "description": "Rent payment", "category": "Bills", "amount": 22000, "type": "expense"},
    {"date": "2025-06-05", "description": "Freshmart groceries", "category": "Food", "amount": 2480, "type": "expense"},
    {"date": "2025-06-04", "description": "Metro card recharge", "category": "Transport", "amount": 1200, "type": "expense"},
    {"date": "2025-06-02", "description": "Electricity bill", "category": "Bills", "amount": 1850, "type": "expense"},
    {"date": "2025-05-30", "description": "Online course Product School", "category": "Education", "amount": 4999, "type": "expense"},
    {"date": "2025-05-28", "description": "Cafe coffee", "category": "Food", "amount": 640, "type": "expense"},
    {"date": "2025-05-25", "description": "Myntra order", "category": "Shopping", "amount": 3290, "type": "expense"},
    {"date": "2025-05-22", "description": "Uber rides", "category": "Transport", "amount": 890, "type": "expense"},
    {"date": "2025-05-18", "description": "HealthKart vitamins", "category": "Healthcare", "amount": 1250, "type": "expense"},
    {"date": "2025-05-14", "description": "Netflix subscription", "category": "Entertainment", "amount": 649, "type": "expense"},
    {"date": "2025-05-10", "description": "Freelance project", "category": "Salary", "amount": 12000, "type": "income"},
]

TRAINING_DESCRIPTIONS = [
    "salary payroll wages freelance payment", "grocery supermarket restaurant cafe coffee food",
    "myntra amazon shopping clothing order", "uber metro bus fuel recharge transport",
    "school course tuition books education", "pharmacy doctor hospital medicine health",
    "netflix movie concert entertainment subscription", "rent electricity internet bill insurance",
    "mutual fund stocks investment sip", "miscellaneous payment",
]
TRAINING_LABELS = ["Salary", "Food", "Shopping", "Transport", "Education", "Healthcare", "Entertainment", "Bills", "Investments", "Other"]
