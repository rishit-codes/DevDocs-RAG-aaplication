from rag_app.core.config import get_settings
from rag_app.pipeline.index import run_ingestion


if __name__ == "__main__":
    settings = get_settings()
    pages = run_ingestion(settings)
    print(f"Ingested {len(pages)} pages into {settings.normalized_pages_path}")

