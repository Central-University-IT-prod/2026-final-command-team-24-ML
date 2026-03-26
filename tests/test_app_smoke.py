def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_recommend(client):
    resp = client.post(
        "/recommend",
        json={
            "userId": "smoke-user",
            "postLimit": 3,
            "articleLimit": 1,
            "excludeContentIds": [],
            "signals": {
                "likedTickers": ["SBER"],
                "likedTags": ["investidea"],
                "likedAuthorIds": ["123"],
                "likedContentIds": [],
                "dislikedContentIds": [],
                "subscribedAuthorIds": ["456"],
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] in ("personalized", "hybrid_safe")
    assert len(body["posts"]) == 3
    assert len(body["articles"]) == 1
    assert all(item["reason"] for item in body["posts"])
    assert all(item["reason"] for item in body["articles"])


def test_recommend_updates_metrics(client):
    before = client.get("/metrics").json()

    client.post(
        "/recommend",
        json={"userId": "metrics-user", "postLimit": 1, "articleLimit": 0},
    )

    after = client.get("/metrics").json()
    assert after["total_requests"] == before["total_requests"] + 1
    assert after["fallback_count"] == before["fallback_count"]
