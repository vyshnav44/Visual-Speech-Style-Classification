# Deploy (public link)

The model files live in the **private** Hugging Face model repo
`hardiknanda1/ccv2-runtime-assets`. The app downloads them at startup with a
read token and checks them against `assets/MANIFEST.json`, so visitors can use
the page but cannot download the weights.

You need a Hugging Face **read** token: huggingface.co -> Settings -> Access
Tokens -> New token, type "Read".

## Render (free)

1. Sign up at render.com with your GitHub account.
2. New -> Blueprint -> choose `visual-speech-style-classification`, branch
   `web-interface`. Render reads `render.yaml`.
3. When asked for `HF_TOKEN`, paste the read token. Click Apply.
4. The first build takes about 10 minutes. The link is shown at the top of the
   service page, e.g. `https://speech-style-classifier.onrender.com`.

Free-plan behaviour (tested locally at 512 MB RAM and 0.1 CPU):

- A 22-second clip takes about 3 minutes; longer clips take longer. Peak
  memory was about 450 MB.
- The service sleeps after 15 minutes without visitors; the first visit after
  that takes about a minute to wake up.
- One video is analyzed at a time; other uploads wait.

## Hugging Face Spaces (needs PRO)

Docker Spaces on Hugging Face's CPU tier require a PRO subscription. With one:

```bash
pip install huggingface_hub
HF_TOKEN=<write token> python deploy/hf_deploy.py --user <your HF username> --space-token <read token>
```

This uploads the model files to the private repo, creates the public Space
`<user>/speech-style-classifier` and uploads the app.

## Other Docker hosts

The `Dockerfile` works on any Docker host (Cloud Run, Fly.io, Railway). Set
`HF_MODEL_REPO` and `HF_TOKEN`, or mount the model files at
`/app/assets/imported`. The app listens on `$PORT` (default 7860). Give it at
least 512 MB of RAM.

If the page says the model files are not installed, check the service logs:
the startup step prints whether the download or checksum check failed.
