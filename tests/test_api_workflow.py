import io
import json

from fastapi.testclient import TestClient

import emolingua.api.main as api_module
import emolingua.data.manager as manager
import emolingua.pipeline as pipeline


def test_upload_process_analysis_and_exports(tmp_path, monkeypatch):
    monkeypatch.setattr(manager, "DB_PATH", tmp_path / "metadata.sqlite3")
    monkeypatch.setattr(manager, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(manager, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(api_module, "OUTPUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", tmp_path / "outputs")
    client = TestClient(api_module.app)
    csv = (
        "text,lang,sent_gold_orig\n"
        '"Lovely day 😊 😂",en,positive\n'
        '"Terrible day 😢",en,negative\n'
        '"आज अच्छा है 😊🙏",hi,positive\n'
        '"ಚೆನ್ನಾಗಿದೆ 😊",kn,positive\n'
    ).encode()

    upload = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("sample.csv", io.BytesIO(csv), "text/csv")},
        data={"name": "integration"},
    )
    assert upload.status_code == 201
    dataset_id = upload.json()["dataset_id"]

    queued = client.post(
        f"/api/v1/datasets/{dataset_id}/process", json={"models": False, "intent": False}
    )
    assert queued.status_code == 202
    job = client.get(f"/api/v1/jobs/{queued.json()['job_id']}")
    assert job.status_code == 200
    assert job.json()["status"] == "completed"

    stats = client.get(f"/api/v1/datasets/{dataset_id}/emoji-stats?top_k=10")
    assert stats.status_code == 200
    assert any(item["emoji"] == "😊" for item in stats.json()["items"])
    cooccurrence = client.get(
        f"/api/v1/datasets/{dataset_id}/cooccurrence?lang=en&kind=emoji&top_k=10&min_count=1"
    )
    assert cooccurrence.status_code == 200
    assert cooccurrence.json()["items"][0]["count"] == 1
    distribution = client.get(
        f"/api/v1/datasets/{dataset_id}/distribution?axis=sentiment&source=gold"
    )
    assert distribution.json()["labels"]["positive"] == 3
    compare = client.get(
        f"/api/v1/datasets/{dataset_id}/compare?emoji=😊&langs=en,hi&axis=gold"
    )
    assert compare.status_code == 200
    context = client.get(f"/api/v1/datasets/{dataset_id}/context?emoji=😊")
    assert context.json()["n"] == 3
    evaluation = client.get(f"/api/v1/evaluation/{dataset_id}")
    assert evaluation.json()["overall"]["n"] == 0
    assert client.get(f"/api/v1/export/{dataset_id}?format=csv").status_code == 200
    assert client.get(f"/api/v1/annotation/sample/{dataset_id}?n=3").status_code == 200
    records = json.loads(client.get(f"/api/v1/export/{dataset_id}?format=json").content)
    annotation = f"uid,intent,sentiment\n{records[0]['uid']},gratitude,positive\n".encode()
    imported = client.post(
        f"/api/v1/annotation/import/{dataset_id}",
        files={"file": ("annotations.csv", io.BytesIO(annotation), "text/csv")},
    )
    assert imported.status_code == 200
    assert imported.json()["n_imported"] == 1
    merged = json.loads(client.get(f"/api/v1/export/{dataset_id}?format=json").content)
    assert merged[0]["sent_gold"] == records[0]["sent_gold"]
    assert merged[0]["sent_gold_manual"] == "positive"
    assert merged[0]["sent_gold_manual_source"] == "manual"
