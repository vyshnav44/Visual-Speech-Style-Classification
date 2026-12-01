# Deploy to Hugging Face Spaces (free, public link)

The upload page runs as a public Docker Space on the free CPU tier. The model
files live in a separate **private** model repo; the Space downloads them at
startup with a read token, so visitors can use the page but cannot download
the weights.

Result: `https://huggingface.co/spaces/<user>/speech-style-classifier`

## One-time steps

1. Create a free account at huggingface.co.
2. Create two access tokens (Settings -> Access Tokens):
   - a **write** token, used once to publish;
   - a **read** token, stored in the Space so it can fetch the model files.
3. From the repository root, with the model files imported into
   `assets/imported/` (see `DATA_AND_MODEL_ASSETS.md`):

```bash
pip install huggingface_hub
HF_TOKEN=<write token> python deploy/hf_deploy.py --user <your HF username> --space-token <read token>
```

This creates the private repo `<user>/ccv2-runtime-assets` with the 13 model
files, creates the public Space `<user>/speech-style-classifier`, sets the
`HF_MODEL_REPO` variable and the `HF_TOKEN` secret, and uploads the app.

If you leave out `--space-token`, add the read token by hand afterwards:
Space -> Settings -> Variables and secrets -> New secret, name `HF_TOKEN`.
Then Settings -> Restart this Space.

The first build takes about 5-10 minutes. Re-run the same command to push
code changes.

## Notes

- Free Spaces sleep after a period without visitors; the first visit after
  that takes about a minute to start.
- One video is analyzed at a time; other uploads wait in a queue.
- Uploads are deleted right after analysis. Results stay in memory for one hour.
- Check the Space's Logs tab if the page says model files are not installed:
  the startup step prints whether the download or checksum check failed.

## Other Docker hosts

The `Dockerfile` works on any Docker host (Render, Railway, Fly.io, Cloud Run).
Set `HF_MODEL_REPO` and `HF_TOKEN` there, or mount the model files at
`/app/assets/imported`. The app listens on `$PORT` (default 7860).
