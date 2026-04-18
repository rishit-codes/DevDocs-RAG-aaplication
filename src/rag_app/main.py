from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from rag_app.api.routes import router

app = FastAPI(title="Dev Docs RAG", version="0.1.0")
app.include_router(router)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

