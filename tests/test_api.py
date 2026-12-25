from fastapi.testclient import TestClient
from app.main import app
c = TestClient(app)

def test_quality_detects_injected_issues():
    q = c.get("/api/datasets/irrigation/quality").json()
    assert q["score"] < 100 and any(x["name"] == "Uniqueness" and x["score"] < 100 for x in q["checks"])

def test_train_regression_metrics():
    r = c.post("/api/models/train", json={"dataset": "yield", "algorithm": "ridge", "cv": 3}).json()
    assert {"MAE", "RMSE", "R2"} <= set(r["test"]) and r["origin"] == "demo_synthetic"

def test_crop_predict_labels_demo():
    r = c.post("/api/predict/crop", json={}).json()
    assert r["origin"] == "demo_synthetic" and 0 <= r["confidence"] <= 1

def test_bad_algorithm_is_400():
    assert c.post("/api/models/train", json={"dataset": "crop", "algorithm": "ridge"}).status_code == 400
