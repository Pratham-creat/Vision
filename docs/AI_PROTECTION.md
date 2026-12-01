# AI face-privacy protection

Vision's `adversarial` mode is a built-in, local research baseline. It detects the largest face in an uploaded image, then optimizes small bounded RGB changes against two independently trained FaceNet identity encoders (VGGFace2 and CASIA-Webface). The protected face crop is restored into the original image; pixels outside that crop remain unchanged.

## Install

From the repository root, activate the project's virtual environment and install the optional models:

```powershell
python -m pip install -r backend/requirements-protection.txt
```

The first protection run downloads pretrained weights and may require an internet connection. The models run on CPU by default. This can take time, especially on an 8 GB laptop.

## Use

Start the backend and frontend as described in the main README. Upload a clear, front-facing image with one visible face, select **AI privacy protection (FaceNet)**, and run the protection. The default is a 4/255 maximum per-channel pixel budget, 40 optimization iterations, and four expectation-over-transformations samples. The original image is retained.

The endpoint is `POST /api/v1/protection/optimize`. It returns the protected image, difference map, PSNR, SSIM, CIEDE2000, maximum channel delta, and before/after surrogate identity objective.

## Scope and limitations

- The built-in objective targets identity embeddings from two FaceNet models. It is relevant to identity extraction and may transfer to some identity-conditioned face manipulation pipelines.
- It does **not** include a differentiable face-morphing or face-swap generator. It therefore does not establish protection against those systems. Morphing and swapping resistance must be measured against separate, held-out tools.
- Only the largest detected face is protected. Other faces and the rest of the image remain unchanged.
- Detection can fail on profiles, occlusion, very small faces, unusual lighting, or multiple overlapping faces.
- Recompression, resizing, cropping, screenshots, denoising, and adaptive preprocessing may weaken or remove the perturbation.
- No static image modification can guarantee failure across all AI systems. A lower FaceNet similarity score is not proof of universal protection.

## Evaluation

Use images with permission. Compare original and protected images using the same recognition, morphing, and face-swap systems and settings. Record identity verification rates, morph/swap success rates, face-detection/alignment failures, and image-quality metrics. Include held-out systems and JPEG/resize/crop robustness tests. Do not claim protection unless the measured attack success rate falls while human-visible quality remains acceptable.
