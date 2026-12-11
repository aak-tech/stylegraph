from fastapi.testclient import TestClient

from stylegraph import gateway


def get_client():
    return TestClient(gateway.app)


def test_full_api_surface(catalog):
    with get_client() as client:  # context manager runs startup training
        assert client.get("/health").json()["status"] == "ok"

        r = client.get("/search", params={"q": "red dress"})
        assert r.status_code == 405  # POST only
        r = client.post("/search", params={"q": "red dress", "top_k": 5})
        assert r.status_code == 200 and len(r.json()) == 5
        assert {"item_id", "score", "title", "risk"} <= set(r.json()[0])

        img = catalog.iloc[0]["image_path"]
        with open(f"data/sample/{img}", "rb") as f:
            r = client.post("/search", files={"image": ("q.png", f, "image/png")})
        assert r.status_code == 200 and len(r.json()) > 0

        uid = "user_0000"
        r = client.get(f"/recommend/{uid}")
        assert r.status_code == 200 and len(r.json()) > 0

        iid = catalog.iloc[0]["item_id"]
        r = client.get(f"/risk-score/{iid}")
        assert r.status_code == 200 and 0 <= r.json()["risk_score"] <= 1

        assert client.get("/risk-score/nope").status_code == 404
        assert b"stylegraph_request" in client.get("/metrics").content
