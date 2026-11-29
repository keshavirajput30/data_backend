from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings

# Import API routers
from app.api.datasets import router as datasets_router
from app.api.profiling import router as profiling_router
from app.api.cleaning import router as cleaning_router
from app.api.statistics import router as statistics_router
from app.api.visualization import router as visualization_router
from app.api.correlation import router as correlation_router
from app.api.hypothesis import router as hypothesis_router
from app.api.machine_learning import router as ml_router
from app.api.ai import router as ai_router
from app.api.export import router as export_router

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Intelligent Data Exploration, Statistical Testing & Machine Learning Platform"
)

# Configure CORS
# In production FRONTEND_URL is set to the Netlify URL in the Render dashboard
frontend_url = settings.FRONTEND_URL.rstrip("/")
origins = [
    frontend_url,
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
]

# Allow all origins only in local dev (no FRONTEND_URL configured)
allow_all = frontend_url == "http://localhost:5173"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if allow_all else origins,
    allow_credentials=not allow_all,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers under /api
app.include_router(datasets_router, prefix=settings.API_PREFIX)
app.include_router(profiling_router, prefix=settings.API_PREFIX)
app.include_router(cleaning_router, prefix=settings.API_PREFIX)
app.include_router(statistics_router, prefix=settings.API_PREFIX)
app.include_router(visualization_router, prefix=settings.API_PREFIX)
app.include_router(correlation_router, prefix=settings.API_PREFIX)
app.include_router(hypothesis_router, prefix=settings.API_PREFIX)
app.include_router(ml_router, prefix=settings.API_PREFIX)
app.include_router(ai_router, prefix=settings.API_PREFIX)
app.include_router(export_router, prefix=settings.API_PREFIX)

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "app": settings.PROJECT_NAME,
        "version": settings.VERSION
    }

@app.get("/")
def root():
    return {
        "message": f"Welcome to {settings.PROJECT_NAME} API. Explore docs at /docs."
    }
