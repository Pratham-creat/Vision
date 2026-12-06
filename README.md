# VISION — AI Image Privacy Research Prototype

VISION is a local image-protection prototype that applies bounded adversarial pixel perturbations to a detected face and measures resulting image-quality changes. Its built-in experimental objective uses two pretrained FaceNet identity encoders.

**Important:** the default `adversarial` mode is a FaceNet identity-embedding baseline. Separate, optional **PhotoGuard-style modes** (`photoguard-encoder`, `photoguard-diffusion`) implement the encoder and diffusion attacks from the PhotoGuard paper against a Stable Diffusion inpainting model; see `docs/AI_PROTECTION.md`. Neither guarantees prevention of AI editing, face swaps, morphing, or deepfakes, and the PhotoGuard modes have not been benchmarked against MIT's reference results.

## Main workflow

1. Upload a JPG, PNG, or WebP image (maximum 15 MB).
2. Run local face-privacy perturbation.
3. Compare the original and protected images with the draggable split view.
4. Download the protected PNG and inspect measured quality metrics.
5. Review previous runs in History.

The protection mode targets the largest detected face. Images without a sufficiently clear face are rejected. The original upload is preserved.

## Technology

- Frontend: React, TypeScript, Vite
- API: FastAPI and Pydantic
- Image processing: NumPy, Pillow, OpenCV, scikit-image
- Optional local model stack: PyTorch and facenet-pytorch
- Experiment records: SQLite and SQLAlchemy

## Requirements

- **Python 3.12 recommended** (the FaceNet dependency currently requires older NumPy/Pillow versions that do not install cleanly on Python 3.13)
- Node.js 20+
- Internet connection for the first download of pretrained FaceNet weights
- CPU is supported; a dedicated GPU is not required

## Install — Windows PowerShell

Install Python 3.12 if it is not already installed. Check with:

```powershell
py -3.12 --version
```

Run from the repository root. Use a fresh environment; do not reuse the Python 3.13 virtual environment:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
python -m pip install -r backend\requirements-protection.txt
```

Install frontend dependencies in a separate terminal or after the backend install:

```powershell
Set-Location frontend
npm install
```

PyTorch and pretrained FaceNet weights are sizeable. On an 8 GB machine, run the protection workflow on CPU and close memory-heavy applications.

## Run

Terminal 1 — from the repository root, with the Python 3.12 virtual environment active:

```powershell
uvicorn backend.app.main:app --reload --port 8000
```

Terminal 2:

```powershell
Set-Location frontend
npm run dev
```

Open http://localhost:5173. API documentation is available at http://localhost:8000/docs.

If the frontend cannot connect to the API, create `frontend/.env` with:

```env
VITE_API_URL=http://localhost:8000
```

## API endpoints

- `GET /health`
- `POST /api/v1/images/upload`
- `POST /api/v1/protection/optimize`
- `POST /api/v1/protection/photoguard` (`mode`: `encoder` or `diffusion`; needs `backend/requirements-photoguard.txt` and, realistically, a CUDA GPU)
- `GET /api/v1/images/history`
- `GET /api/v1/images/{image_id}/download?variant=original|modified|difference`

## Reported metrics

PSNR, SSIM, mean CIEDE2000, mean absolute RGB difference, maximum channel difference, changed-pixel percentage, image dimensions, file sizes, and processing duration.

These are image-quality measurements. They do not measure whether a particular image-editing model was successfully blocked. The optimization objective is a surrogate identity-embedding objective; it should not be presented as measured face-swap or deepfake prevention.

## Research limitations

- Only the largest detected face is processed.
- Face detection may fail for profiles, occlusions, small faces, or poor lighting.
- JPEG recompression, resizing, cropping, screenshots, denoising, and adaptive preprocessing can weaken the perturbation.
- The project does not include a differentiable face-swap or morphing generator.
- Results must be evaluated on held-out recognition and editing systems before making transfer or robustness claims.
- No image perturbation can guarantee protection against all current or future AI systems.

## Tests

From the repository root:

```powershell
python -m pytest backend\tests
```

Frontend production build:

```powershell
Set-Location frontend
npm run build
```

A successful build is not evidence that the protection objective works against external AI editing systems; those require separate controlled evaluation.
