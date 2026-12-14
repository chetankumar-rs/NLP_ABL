from fastapi.testclient import TestClient

import emolingua.api.main as api_module
from emolingua.api.main import BatchItem, app


def test_health_endpoint_reports_cpu_or_gpu_device():
    response = TestClient(app).get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["device"]


def test_prediction_rejects_empty_text_before_model_loading():
    response = TestClient(app).post("/api/v1/predict", json={"text": ""})
    assert response.status_code == 422


def test_batch_prediction_preserves_duplicate_retweet_and_long_rows(monkeypatch):
    def fake_classify(records, *, intent_labels):
        assert intent_labels
        result = records.copy()
        result["sent_pred"] = "positive"
        result["sent_pred_noemoji"] = "positive"
        result["sent_prob"] = [{"positive": 1.0}] * len(result)
        result["sent_prob_noemoji"] = [{"positive": 1.0}] * len(result)
        result["emoji_sentiment_shift"] = 0.0
        result["intent_top"] = [[{"label": "greeting", "score": 0.9}]] * len(result)
        return result

    monkeypatch.setattr(api_module, "classify_records", fake_classify)
    long_text = "A repeated sample message. " * 25
    items = [
        BatchItem(id="first", text="Same message 😊", language="en"),
        BatchItem(id="duplicate", text="Same message 😊", language="en"),
        BatchItem(id="retweet", text="RT @person: A shared message 😊", language="en"),
        BatchItem(id="long", text=long_text, language="en"),
    ]

    results = api_module._predict_items(items)

    assert [result["id"] for result in results] == [
        "first",
        "duplicate",
        "retweet",
        "long",
    ]
    assert len(results) == len(items)
