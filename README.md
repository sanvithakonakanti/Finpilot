# FinPilot

FinPilot is a personal finance dashboard for tracking transactions, understanding spending, and planning toward financial goals. It includes a React frontend and a FastAPI backend backed by a local SQLite database.

## Features

- Overview dashboard with balances, income, expenses, and savings
- Transaction history, CSV import, and category updates
- Analytics, spending forecasts, budgets, and financial goals
- Demo sign-in and optional Google OAuth
- Optional bank linking and transaction sync through Plaid
- Responsive dashboard UI with charts and financial insights

## Tech stack

- Frontend: React, Vite, Recharts
- Backend: FastAPI, SQLite, pandas, NumPy, scikit-learn

## Run locally

Start the backend from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

In another terminal, start the frontend:

```powershell
cd FinPilot/frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). The frontend uses `http://localhost:8000` as its API by default. To use a different backend URL, set `VITE_API_URL` in the frontend environment.

The backend health check is at [http://localhost:8000/health](http://localhost:8000/health), and interactive API documentation is at [http://localhost:8000/docs](http://localhost:8000/docs).

## Demo sign-in

The backend initializes a local demo account on first startup:

- Email: `demo@finpilot.local`
- Password: `demo1234`

This account and its sample transactions are for local demonstration only.

## Optional integrations

Google sign-in and Plaid bank linking are disabled until configured. Copy `backend/.env.example` to `backend/.env` and set the credentials for the integrations you want to use. Keep the `.env` file private; it is ignored by Git.

For Google OAuth, register this redirect URI with your OAuth client:

```text
http://localhost:8000/api/auth/google/callback
```

Plaid can be configured to use its sandbox environment with sandbox credentials. The frontend and backend URLs can also be adjusted through `FRONTEND_URL`, `OAUTH_REDIRECT_BASE`, and `VITE_API_URL` where needed.

## Data and development

The backend stores users, sessions, transactions, and bank connection data in `backend/finpilot.db`. The database is created locally at startup and is not included in the repository.

Run frontend checks from `FinPilot/frontend`:

```powershell
npm run lint
npm run build
```

## Deploy on Render

The root `render.yaml` defines a free web service that builds and serves both the frontend and API. It stores SQLite data in ephemeral storage, so accounts and transactions can be lost when the service restarts or redeploys. In the Render Dashboard, create a new Blueprint from this GitHub repository and apply it to deploy.

Render's free web services can spin down when idle and don't include persistent disks. Upgrade to a paid service and attach persistent storage before using real financial data.

After the service is live, configure optional Google OAuth secrets in the Render environment settings. Set `FRONTEND_URL` and `OAUTH_REDIRECT_BASE` to the service's public URL, and register `<service-url>/api/auth/google/callback` as the Google OAuth redirect URI. Add Plaid credentials there too if bank linking is needed.


## Live demo

[Open FinPilot](https://finpilot-44ze.onrender.com)
