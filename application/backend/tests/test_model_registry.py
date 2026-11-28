def test_list_models(client):
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert isinstance(data["data"], list)
    assert len(data["data"]) >= 2


def test_get_preprocessing_profiles(client):
    response = client.get("/api/v1/models/preprocessing-profiles")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    profiles = data["data"]
    profile_ids = [p["profile_id"] for p in profiles]
    assert "deep_sar_png_v1" in profile_ids
    assert "geometric_features_v1" in profile_ids
