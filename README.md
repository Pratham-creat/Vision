# VISION

VISION is a local, research-oriented image perturbation workstation. It applies bounded RGB, chrominance, CIELAB-constrained, or fused combined perturbations and reports measurable similarity results. It does **not** claim universal protection against machine-vision systems; AI evaluation is an optional adapter surface and is clearly reported as unavailable until configured.

## Architecture

- `engine/` — independent NumPy/Pillow/OpenCV/scikit-image processing modules.
- `backend/` — FastAPI routes, Pydantic validation, SQLite experiment history, and safe image storage.
- `frontend/` — React + Vite + TypeScript + Tailwind UI with a compact imaging-workstation layout.

## Requirements and installation

Python 3.11+ and Node.js 20+ are recommended.

### macOS/Linux

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
cd frontend
npm install
```

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
Set-Location frontend
npm install
```

## Run

From the repository root, start the API:

```bash
uvicorn backend.app.main:app --reload --port 8000
```

In another terminal:

```bash
cd frontend
npm run dev
```

PowerShell equivalents:

```powershell
uvicorn backend.app.main:app --reload --port 8000
Set-Location frontend
npm run dev
```

Open `http://localhost:5173`. Configure `VITE_API_URL` if the backend is hosted elsewhere. The backend stores files and the SQLite database under `storage/`; the original upload is never overwritten.

## API

- `GET /health`
- `GET /api/v1/capabilities`
- `POST /api/v1/images/upload` multipart field `file`
- `POST /api/v1/images/process` JSON: `image_id`, `method`, `budget`, `iterations`, `seed`
- `POST /api/v1/images/compare`
- `GET /api/v1/images/history`
- `GET /api/v1/images/{image_id}`
- `GET /api/v1/images/{image_id}/download?variant=original|modified|difference`
- `POST /api/v1/evaluation/metrics`
- `POST /api/v1/evaluation/ai`
- `POST /api/v1/protection/optimize` (optional local PyTorch model-aware protection)

Interactive OpenAPI documentation is available at `/docs`.

## Perturbation methods

RGB mode averages reproducible noise proposals and enforces the configured maximum per-channel RGB displacement. Chrominance mode perturbs YCrCb chroma, converts back to RGB, then enforces the same per-channel displacement bound. Perceptual mode proposes CIELAB chroma changes and checks the final quantized RGB image against the configured per-pixel CIEDE2000 threshold; pixels that cannot satisfy the threshold are restored to their original values. Combined mode generates independently seeded RGB, chrominance, and perceptual proposals, averages their RGB deltas, and enforces a final per-channel RGB displacement bound. It is an experimental fusion baseline, not an optimizer; evaluate it against each individual method rather than assuming it is more robust. These methods are image-processing controls, not guaranteed model defenses. The optional adversarial mode detects the largest face and optimizes a bounded perturbation against two built-in FaceNet identity encoders. Install `backend/requirements-protection.txt`; pretrained weights download on first use. This is an identity-privacy research baseline, not a proven defense against every face-morphing or face-swap generator. See [docs/AI_PROTECTION.md](docs/AI_PROTECTION.md).

## Metrics

The backend computes PSNR, SSIM, mean CIEDE2000, mean absolute RGB difference, maximum channel difference, changed-pixel percentage, dimensions, file sizes, and processing duration. LPIPS is intentionally not required so the core application remains lightweight and deterministic; it can be added as a separate optional adapter.

## Testing

```bash
pytest backend/tests
```

```powershell
python -m pytest backend\tests
```

Tests cover perturbation bounds, zero-budget identity, deterministic output, invalid configurations, upload validation, API processing, and optional protection dependency handling.

## Research methodology and limitations

Record the method, budget, iterations, seed, metrics, and processing time for each experiment. Compare original and modified images under controlled settings, then evaluate compatible models through an explicit adapter that returns labels and confidence values. No API key is bundled, no model result is fabricated, and an unavailable adapter is reported as “AI evaluation not configured.” Results are image/model/dataset specific and should not be generalized without an appropriate benchmark.


## Model-aware protection

Install PyTorch separately using a wheel compatible with your CPU/CUDA runtime:

```powershell
python -m pip install -r backend/requirements-protection.txt
$env:VISION_PROTECTION_ADAPTER = "your_adapter_module:load_models"
uvicorn backend.app.main:app --reload --port 8000
```

The built-in protection requires `facenet-pytorch` and downloads pretrained FaceNet weights on first use. It protects the largest detected face only. It is a research baseline, not a universal defense: transfer to held-out AI systems must be measured, including morphing, face swaps, recompression, resizing, cropping, screenshots, and preprocessing. See [docs/AI_PROTECTION.md](docs/AI_PROTECTION.md).
