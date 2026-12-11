# Deploy the ODIR research demo

## Streamlit Community Cloud without Docker

Community Cloud hosts the app from GitHub and provides a public `streamlit.app` address. Use this route if you do not have your own server. The hosted entry point is `deploy/streamlit_app.py`.

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and grant access to the project repository.
2. Confirm you can transfer the two trained checkpoints for a hosted research demo. In Hugging Face, create a **private model repository**. Upload only `checkpoints/both_eyes.pt` and `checkpoints/left_eye.pt` to its root. Create a [fine-grained access token](https://huggingface.co/docs/hub/security-tokens) that can read that model repository.
3. Push the deployment changes to GitHub. On Streamlit's **Create app** screen, choose `MKIILeague/Ocular_Disease_recognition`, the branch with those changes, and main file `deploy/streamlit_app.py`. Set **Python 3.14** in Advanced settings and enter the following in **Secrets**, using your own values.

```toml
ODIR_HF_MODEL_REPO = "your-hugging-face-username/your-private-model-repo"
ODIR_HF_TOKEN = "your-fine-grained-read-token"
```

4. Deploy the app. Once it starts, upload a permitted test pair and verify the research result, photo controls, and explanation. Community Cloud has resource limits, so check model startup and CPU inference on the hosted instance before sharing the URL. Follow [Streamlit's deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) for the dashboard controls.

The hosted entry point checks that each downloaded checkpoint matches the v1 weight file paired with the versioned cutoffs. Keep the token in Streamlit Secrets and the photos and checkpoints out of GitHub.

## Docker configuration

The Docker image runs the Streamlit app on CPU at port `7860`. It uses upload mode, so visitors supply test photo pairs they have permission to share. The app processes photos on the host and uses the built-in explanation generator. The image contains the v1 validation cutoffs and clinical knowledge base. Provide `both_eyes.pt` and `left_eye.pt` separately from private host storage.

## Preview the public configuration locally

From PowerShell in the repository root with a Linux Docker engine running:

```powershell
docker build -t odir-demo .
$weights = (Resolve-Path -LiteralPath './checkpoints').Path
docker run --rm -p 127.0.0.1:7860:7860 `
  --mount "type=bind,source=$weights/both_eyes.pt,target=/app/checkpoints/both_eyes.pt,readonly" `
  --mount "type=bind,source=$weights/left_eye.pt,target=/app/checkpoints/left_eye.pt,readonly" `
  odir-demo
```

Open [the local preview](http://127.0.0.1:7860) and check it with a permitted test pair. Confirm that the app returns a research result for an accepted pair and that the overlay and review download work. The Streamlit health endpoint is `/_stcore/health`.

## Host a public link

Use a Linux Docker host with HTTPS and private storage for the two checkpoints. Map the storage read-only under `/app/checkpoints` and direct HTTPS traffic to the container's port `7860`, including WebSocket connections. Start with a private preview of the same configuration and run the upload check before making the URL public.

For a managed option, use a [Hugging Face Docker Space](https://huggingface.co/docs/hub/spaces-sdks-docker) with `sdk: docker` and `app_port: 7860` in its Space README metadata. The two checkpoint filenames can sit at the root of a private model repository [mounted read-only](https://huggingface.co/docs/huggingface_hub/guides/manage-spaces#mount-volumes-in-your-space) at `/app/checkpoints`. A Docker Space requires a compute-enabled account. Review the plan before creating the Space.

Keep the dataset, exported photo library, workbook outputs, patient metadata, and secrets out of the host repository and build context. Before transferring the checkpoints to a host or sharing the demo publicly, confirm that the hosted use is permitted under the dataset terms and any project agreements.
