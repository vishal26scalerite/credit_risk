# Public Demo Deployment

This repository has two app modes:

- `streamlit_public_app.py`: recruiter-safe public demo. No live training, no Flask dependency, no raw dataset dependency.
- `streamlit_app.py` + `flask_app.py`: local model studio with training launcher, artifact inspection, and API-backed scoring.

For public links, deploy `streamlit_public_app.py` or `app.py`.

## Recommended: Streamlit Community Cloud

1. Push the repository to GitHub.
2. Create a new app in Streamlit Community Cloud.
3. Set the main file path to:

```text
streamlit_public_app.py
```

4. Use the repository root as the app root.
5. Deploy.

The root `requirements.txt` works, but installs local-studio dependencies too. For a lean public-demo branch, replace it with `requirements-public.txt`.

## Hugging Face Spaces

1. Create a new Space with the Streamlit SDK.
2. Upload or connect this repository.
3. Use `app.py` as the app entrypoint.
4. Use `requirements-public.txt` as the dependency list for a lean deployment.

## What Is Disabled Publicly

- live model training
- hyperparameter search jobs
- local LLM dependency
- full raw dataset access

The public app only reads saved artifacts under `outputs/` and optionally loads the saved champion model for a small scoring demo.

## Recruiter Demo Story

Use the public URL to show:

- model comparison across six classifiers
- validation metrics and cross-validation stability
- leakage review and policy-feature caveats
- threshold and business-impact simulation
- champion/challenger registry
- lightweight scoring demo
- resume-ready project framing

The deeper local version remains available in the repo for technical walkthroughs.
