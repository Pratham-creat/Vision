import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from engine.perturbation.photoguard import (  # noqa: E402
    diffusion_attack, encoder_attack, working_size,
)


def _frozen(module):
    for p in module.parameters():
        p.requires_grad_(False)
    return module.eval()


@pytest.fixture(scope="module")
def fake_encoder():
    torch.manual_seed(0)
    net = _frozen(nn.Sequential(nn.Conv2d(3, 4, 8, stride=8), nn.Tanh()))
    return net


@pytest.fixture(scope="module")
def fake_edit():
    torch.manual_seed(1)
    a = _frozen(nn.Conv2d(3, 3, 3, padding=1))
    b = _frozen(nn.Conv2d(3, 3, 3, padding=1))

    def edit(x, mask):
        return torch.tanh(a(x * (1 - mask)) + mask * b(x))

    return edit


def _image(h=96, w=128, seed=3):
    return np.random.default_rng(seed).integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_working_size_snaps_to_multiples_of_eight_and_caps_long_side():
    assert working_size(1000, 2000, 512) == (256, 512)
    h, w = working_size(37, 53, 512)
    assert h % 8 == 0 and w % 8 == 0 and min(h, w) >= 64
    assert working_size(300, 300, 512) == (304, 304)


def test_zero_budget_returns_exact_copy():
    img = _image()
    result = encoder_attack(img, encode=None, budget=0)
    assert np.array_equal(result.image, img) and result.max_channel_delta == 0


@pytest.mark.parametrize("kwargs", [{"budget": -1}, {"budget": 33}, {"iterations": 0}, {"max_side": 10}])
def test_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        encoder_attack(_image(), encode=None, **kwargs)


def test_invalid_image_rejected():
    with pytest.raises(ValueError):
        encoder_attack(np.zeros((8, 8), dtype=np.uint8), encode=None)
    with pytest.raises(ValueError):
        diffusion_attack(np.zeros((8, 8, 3), dtype=np.float32), edit=None)


def test_encoder_attack_respects_budget_and_reduces_loss(fake_encoder):
    img = _image()
    result = encoder_attack(img, fake_encoder, budget=8, iterations=40, max_side=128)
    assert result.image.shape == img.shape and result.image.dtype == np.uint8
    assert 0 < result.max_channel_delta <= 8
    assert result.loss_after < result.loss_before


def test_encoder_attack_is_deterministic(fake_encoder):
    img = _image()
    a = encoder_attack(img, fake_encoder, budget=6, iterations=10, seed=7)
    b = encoder_attack(img, fake_encoder, budget=6, iterations=10, seed=7)
    assert np.array_equal(a.image, b.image)


def test_encoder_attack_resizes_and_restores_original_resolution(fake_encoder):
    img = _image(h=301, w=517)  # not multiples of 8, larger than max_side
    result = encoder_attack(img, fake_encoder, budget=6, iterations=10, max_side=128)
    assert result.image.shape == img.shape
    assert result.working_size[0] % 8 == 0 and max(result.working_size) <= 136
    assert result.max_channel_delta <= 6


def test_diffusion_attack_respects_budget_and_reduces_loss(fake_edit):
    img = _image()
    result = diffusion_attack(img, fake_edit, budget=8, iterations=40, max_side=128)
    assert 0 < result.max_channel_delta <= 8
    assert result.loss_after < result.loss_before
    assert result.mode == "diffusion"


def test_pixels_stay_in_valid_range_on_saturated_image(fake_encoder):
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    result = encoder_attack(img, fake_encoder, budget=16, iterations=10)
    assert result.image.dtype == np.uint8
    assert int(result.image.min()) >= 255 - 16


def _upload(client):
    from io import BytesIO
    from PIL import Image
    output = BytesIO()
    Image.fromarray(_image(96, 128)).save(output, "PNG")
    response = client.post("/api/v1/images/upload", files={"file": ("s.png", output.getvalue(), "image/png")})
    return response.json()["image_id"]


@pytest.mark.parametrize("mode", ["encoder", "diffusion"])
def test_photoguard_route_end_to_end_with_fake_models(monkeypatch, fake_encoder, fake_edit, mode):
    from fastapi.testclient import TestClient
    from backend.app.api import routes
    from backend.app.main import app
    from backend.app.services.photoguard_models import PhotoGuardEncoder, PhotoGuardModels

    cpu = torch.device("cpu")
    monkeypatch.setattr(routes, "load_photoguard_encoder", lambda *a, **k: PhotoGuardEncoder(fake_encoder, cpu, "fake"))
    monkeypatch.setattr(routes, "load_photoguard_models", lambda *a, **k: PhotoGuardModels(fake_encoder, fake_edit, cpu, "fake"))
    monkeypatch.setattr(routes.settings, "photoguard_allow_cpu_diffusion", True)
    with TestClient(app) as client:
        image_id = _upload(client)
        response = client.post("/api/v1/protection/photoguard", json={
            "image_id": image_id, "mode": mode, "budget": 6, "iterations": 5, "max_side": 128})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["mode"] == mode and 0 < body["max_channel_delta"] <= 6
        assert client.get(f"/api/v1/images/{image_id}/download?variant=modified").status_code == 200


def test_photoguard_route_uses_cpu_defaults(monkeypatch, fake_encoder):
    from fastapi.testclient import TestClient
    from backend.app.api import routes
    from backend.app.main import app
    from backend.app.services.photoguard_models import PhotoGuardEncoder

    monkeypatch.setattr(routes, "load_photoguard_encoder", lambda *a, **k: PhotoGuardEncoder(fake_encoder, torch.device("cpu"), "fake"))
    seen = {}
    real = routes.encoder_attack

    def spy(rgb, fn, **kw):
        seen.update(kw)
        return real(rgb, fn, **{**kw, "iterations": 3})  # keep the test fast

    monkeypatch.setattr(routes, "encoder_attack", spy)
    with TestClient(app) as client:
        image_id = _upload(client)
        assert client.post("/api/v1/protection/photoguard", json={"image_id": image_id}).status_code == 200
    assert seen["max_side"] == 256 and seen["device"].type == "cpu"


def test_photoguard_diffusion_refused_on_cpu_before_loading(monkeypatch):
    from fastapi.testclient import TestClient
    from backend.app.api import routes
    from backend.app.main import app

    monkeypatch.setattr(routes, "has_cuda", lambda: False)
    monkeypatch.setattr(routes.settings, "photoguard_allow_cpu_diffusion", False)

    def must_not_load(*a, **k):
        raise AssertionError("large model must not be loaded")

    monkeypatch.setattr(routes, "load_photoguard_models", must_not_load)
    with TestClient(app) as client:
        image_id = _upload(client)
        response = client.post("/api/v1/protection/photoguard", json={"image_id": image_id, "mode": "diffusion"})
        assert response.status_code == 503 and "CUDA" in response.json()["detail"]


def test_photoguard_route_reports_missing_diffusers(monkeypatch):
    from fastapi.testclient import TestClient
    from backend.app.api import routes
    from backend.app.main import app

    def boom(*a, **k):
        raise RuntimeError("PhotoGuard modes need torch and diffusers.")

    monkeypatch.setattr(routes, "load_photoguard_encoder", boom)
    with TestClient(app) as client:
        image_id = _upload(client)
        response = client.post("/api/v1/protection/photoguard", json={"image_id": image_id})
        assert response.status_code == 503


def test_capabilities_reports_photoguard_and_cuda_flags():
    from fastapi.testclient import TestClient
    from backend.app.main import app

    with TestClient(app) as client:
        body = client.get("/api/v1/capabilities").json()
    assert "photoguard-encoder" in body["protection"] and "photoguard-diffusion" in body["protection"]
    assert isinstance(body["cuda_available"], bool) and isinstance(body["photoguard_configured"], bool)
