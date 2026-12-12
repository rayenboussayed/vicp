"""Integration: /api/shot endpoints browse recipes and stage shots."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from vicp.core.service import Service
from vicp.server.web.app import create_app


@pytest.fixture
def client(sync_svc: Service) -> Iterator[TestClient]:
    with TestClient(create_app(sync_svc)) as c:
        yield c


def test_list_and_get_recipes(client: TestClient) -> None:
    all_recipes = client.get("/api/shot/recipes").json()
    assert len(all_recipes) >= 100
    camera = client.get("/api/shot/recipes", params={"category": "camera"}).json()
    assert camera and all(r["category"] == "camera" for r in camera)
    searched = client.get("/api/shot/recipes", params={"query": "zoom"}).json()
    assert searched
    one = client.get(f"/api/shot/recipes/{all_recipes[0]['id']}").json()
    assert one["id"] == all_recipes[0]["id"]
    assert client.get("/api/shot/recipes/nope-nope").status_code == 404


def test_apply_recipe_and_sequence(client: TestClient, sync_svc: Service) -> None:
    sid = sync_svc.create_session("shot").id
    applied = client.post("/api/shot/apply", json={"session_id": sid, "name": "one", "recipe_id": "crash-zoom-punch"})
    assert applied.status_code == 200 and applied.json()["recipe"] == "crash-zoom-punch"
    sequenced = client.post(
        "/api/shot/sequence",
        json={
            "session_id": sid,
            "name": "promo",
            "recipe_ids": ["crash-zoom-punch", "radial-wave"],
            "total_frames": 120,
        },
    )
    assert sequenced.status_code == 200 and sequenced.json()["end_f"] == 120
    missing = client.post("/api/shot/apply", json={"session_id": sid, "name": "x", "recipe_id": "missing"})
    assert missing.status_code == 404
    bad = client.post(
        "/api/shot/sequence", json={"session_id": sid, "name": "x", "recipe_ids": ["nope"], "total_frames": 120}
    )
    assert bad.status_code == 400
