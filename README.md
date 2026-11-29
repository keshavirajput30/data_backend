# DataLens AI — Backend API

> FastAPI / Python backend for the DataLens AI analytics platform.

Deployed on **Render** | Frontend on **Netlify**

---

## 🚀 Quick Start (Local)

```bash
pip install -r requirements.txt
cp .env.example .env   # then edit .env with your keys
uvicorn app.main:app --reload --port 8000
# API: http://localhost:8000
# Docs: http://localhost:8000/docs
```

---

## 🌐 Production Deploy (Render)

This project ships with [`render.yaml`](render.yaml) for zero-config Render deployment.

### Steps
1. Push this repository to GitHub (already at https://github.com/keshavirajput30/data_backend).
2. Go to [render.com](https://render.com) → **New → Web Service**.
3. Connect your GitHub account and select this repository.
4. Render auto-detects `render.yaml` — build & start commands are pre-configured.
5. Set the following **environment variables** in the Render dashboard:
   - `GEMINI_API_KEY` → your Google AI Studio key
   - `FRONTEND_URL` → your Netlify URL (e.g. `https://datalens-ai.netlify.app`)
6. Click **Create Web Service**.

Your API will be live at `https://datalens-ai-backend.onrender.com` (or similar).

---

## 🔧 Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | Optional | Google Gemini API key for AI Insights |
| `GEMINI_MODEL` | No | Model name (default: `gemini-2.5-flash`) |
| `FRONTEND_URL` | Yes (prod) | Your Netlify frontend URL for CORS |
| `MAX_UPLOAD_SIZE_MB` | No | Max file upload size (default: `25`) |
| `SESSION_TTL_MINUTES` | No | Session timeout (default: `120`) |

---

## 🧪 Running Tests

```bash
cd backend
pytest tests/ -v
# Expected: 11 passed
```

---

## 📦 Stack

- Python 3.11
- FastAPI + Uvicorn
- Pandas, NumPy, SciPy, Statsmodels
- Scikit-learn
- ReportLab (PDF export)
- google-genai (Gemini API)
