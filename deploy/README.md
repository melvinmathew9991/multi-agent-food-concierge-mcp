# deploy

The server image is the repository's [`Dockerfile`](../Dockerfile): the catalog, indexes, embedding model and the committed photo thumbnails are built in, so the build needs nothing from Wikimedia, and provider keys and tokens are passed at run time, never baked in. Code and data belong to root and the server runs as uid 1000, so it can't change them. The thumbnails are Commons photos redistributed under their licences: `data/raw/attributions.csv` (in the image) credits each one, and so does every dish the server returns; the Space's README should say so. The image runs with `ENVIRONMENT=production`, which needs `ALLOWED_HOSTS`; pass variables one by one rather than a whole `.env`, whose `ENVIRONMENT=development` would override it.

```bash
docker build -t food-concierge .
docker run --rm -p 7860:7860 -e ALLOWED_HOSTS=127.0.0.1:7860,localhost:7860 -e GROQ_API_KEY food-concierge
python scripts/ops/smoke_deploy.py http://127.0.0.1:7860
```

The `docker` workflow builds the image, starts it and runs the same smoke test on `main`, on PRs that change the image's inputs, and by hand.

**Hugging Face Space (Phase 4, #121, pending the owner).** The Space (Docker SDK, free CPU) will run the exact image built and smoke-tested in CI: a tag pushes it once to GitHub's container registry, and the Space's Dockerfile is `FROM` that digest. Space secrets: `GROQ_API_KEY`, `GEMINI_API_KEY`, `API_TOKEN_AGENT`, `API_TOKEN_ADMIN`; variables: `ALLOWED_HOSTS` set to the Space's host (production refuses the localhost default) and `TRUSTED_PROXY_HOPS=1`, so rate limits see each visitor's address rather than the Space proxy's. `MODEL_THREADS` can stay blank: the models then use the Space's cores, up to 4 (#168). No staging Space for now.

Streamlit Community Cloud notes come in Phase 7. Bedrock stays off by default and is stub-tested only.
