from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes import analysis, history
from .database import init_db

app = FastAPI(title="AI Image Quality Analyzer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analysis.router, prefix="/api")
app.include_router(history.router, prefix="/api")


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/health")
def health():
    return {"status": "healthy"}
