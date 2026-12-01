from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app


def test_health_and_upload_validation():
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        response = client.post("/api/v1/images/upload", files={"file": ("bad.txt", BytesIO(b"no"), "text/plain")})
        assert response.status_code == 415


def test_upload_and_process():
    output = BytesIO()
    Image.new("RGB", (10, 8), (120, 80, 50)).save(output, "PNG")
    with TestClient(app) as client:
        uploaded = client.post("/api/v1/images/upload", files={"file": ("sample.png", output.getvalue(), "image/png")})
        assert uploaded.status_code == 200
        image_id = uploaded.json()["image_id"]
        processed = client.post("/api/v1/images/process", json={"image_id": image_id, "method": "rgb", "budget": 2, "seed": 1})
        assert processed.status_code == 200
        assert processed.json()["metrics"]["ssim"] <= 1
        assert client.get(f"/api/v1/images/{image_id}/download?variant=modified").status_code == 200


def test_protection_endpoint_reports_missing_optional_models(monkeypatch):
    from backend.app.api import routes
    monkeypatch.setattr(routes, "load_protection_models", lambda: (_ for _ in ()).throw(RuntimeError("Built-in AI protection needs facenet-pytorch.")))
    output = BytesIO()
    Image.new("RGB", (10, 8), (120, 80, 50)).save(output, "PNG")
    with TestClient(app) as client:
        uploaded = client.post("/api/v1/images/upload", files={
            "file": ("sample.png", output.getvalue(), "image/png")
        })
        image_id = uploaded.json()["image_id"]
        response = client.post("/api/v1/protection/optimize", json={
            "image_id": image_id, "budget": 4, "iterations": 2,
        })
        assert response.status_code == 503
        assert "facenet-pytorch" in response.json()["detail"]


def test_capabilities_expose_face_privacy_protection():
    with TestClient(app) as client:
        capabilities = client.get("/api/v1/capabilities").json()
        assert "adversarial" in capabilities["protection"]
        assert "combined" in capabilities["methods"]


def test_external_evaluation_records_chatgpt_or_gemini_output():
    from backend.app.services.image_service import path_for

    output = BytesIO()
    Image.new("RGB", (32, 24), (120, 80, 50)).save(output, "PNG")
    with TestClient(app) as client:
        uploaded = client.post("/api/v1/images/upload", files={
            "file": ("source.png", output.getvalue(), "image/png")
        })
        assert uploaded.status_code == 200
        image_id = uploaded.json()["image_id"]
        path_for(image_id, "modified").write_bytes(output.getvalue())
        generated = BytesIO()
        Image.new("RGB", (40, 30), (20, 30, 40)).save(generated, "PNG")
        response = client.post(
            "/api/v1/evaluation/external",
            data={
                "image_id": image_id,
                "provider": "chatgpt",
                "outcome": "distorted",
                "notes": "manual black-box test",
            },
            files={"file": ("generated.png", generated.getvalue(), "image/png")},
        )
        assert response.status_code == 200
        assert response.json()["recorded"] is True
        assert response.json()["provider"] == "chatgpt"
        assert response.json()["output_width"] == 40
