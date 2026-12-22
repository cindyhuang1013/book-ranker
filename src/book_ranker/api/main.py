from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse

from book_ranker.api.deps import get_recommender
from book_ranker.api.schemas import Book, Options, SearchRequest, SearchResponse

RecDep = Annotated[object, Depends(get_recommender)]
STATIC_DIR = Path(__file__).parent / "static"
TONES = ["All", "Happy", "Surprising", "Angry", "Suspenseful", "Sad"]


def doc_to_book(d) -> Book:
    m = d.metadata
    return Book(
        book_id=m.get("book_id", ""),
        title=m.get("title_and_subtitle", ""),
        authors=m.get("authors", ""),
        category=m.get("simple_categories", ""),
        genres=m.get("genres", ""),
        thumbnail=m.get("thumbnail", ""),
        score=m.get("score"),
    )

def create_app(recommender=None):

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if recommender is None:
            load_dotenv()
            from book_ranker.service import build_recommender
            app.state.recommender = build_recommender()
        else:
            app.state.recommender = recommender
        yield

    app = FastAPI(title="Book Ranker", version="0.1.0", lifespan=lifespan)

    
    @app.get("/", include_in_schema=False)     
    def home():
        return FileResponse(STATIC_DIR / "index.html")
    
    # Use http://localhost:8000/docs to test 
    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/options", response_model=Options)
    def options(rec: RecDep):
        return Options(categories=rec.categories, tones=TONES)

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest, rec: RecDep):
        docs = rec.search(req.query, req.category, req.tone, req.k)
        explanation = rec.explain(req.query, req.category, req.tone, docs) if req.explain else None
        return SearchResponse(
            query=req.query, results=[doc_to_book(d) for d in docs], explanation=explanation
        )

    return app
    


app = create_app()