def test_dataset_summary(client):
    response = client.get("/api/v1/datasets/summary")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    summary = data["data"]
    assert summary["total_scenes"] == 2567
    assert summary["total_patches"] == 125804
    assert summary["patch_size"] == 512
    assert summary["stride"] == 256


def test_dataset_batches(client):
    response = client.get("/api/v1/datasets/batches")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    batches = data["data"]
    assert len(batches) == 6
