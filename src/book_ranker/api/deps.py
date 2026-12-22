from fastapi import HTTPException, Request


def get_recommender(request: Request):
    rec = getattr(request.app.state, "recommender", None)
    if rec is None:
        raise HTTPException(status_code=503, detail="Recommender not loaded")
    return rec
