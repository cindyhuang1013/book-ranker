def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_options(client):
    res = client.get("/options")
    assert res.json()["categories"] == ["All", "Fiction"]


def test_search_returns_books(client):
    res = client.post("/search", json={"query": "harry potter"})
    assert res.status_code == 200
    body = res.json()
    assert [b["title"] for b in body["results"]] == ["Harry Potter", "The Hobbit"]
    assert body["explanation"] is None  # 預設不呼叫 LLM


def test_search_with_explanation(client):
    res = client.post("/search", json={"query": "harry potter", "explain": True})
    assert res.json()["explanation"].startswith("Recommended")


def test_empty_query_rejected(client):
    assert client.post("/search", json={"query": ""}).status_code == 422


def test_invalid_tone_rejected(client):
    assert client.post("/search", json={"query": "x", "tone": "Bored"}).status_code == 422


# ---- UI  ----

def test_home_page_served(client):
    res = client.get("/")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/html")
    assert 'id="search-form"' in res.text


def test_home_page_not_in_api_docs(client):
    assert "/" not in client.get("/openapi.json").json()["paths"]