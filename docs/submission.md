# GHCR submission guide

CodeSwitch Captions is submitted as a **web** project. The default container command starts the
Gradio demo on `0.0.0.0:7860` using CPU inference. The health path is `/` and no login is required.
The final system submission instructions specify the private GitHub Container Registry (GHCR)
with the `:submission` tag. The earlier course document used Docker Hub and a `:final` tag.
We follow the final GHCR instructions. Original course documents and the proposal are archived
locally in the ignored `reports/course-materials/` directory.

## Build and run

Build from the project root after data preparation, training and evaluation have been completed.
The image includes the pinned CPU dependencies, base model, best LoRA adapter, validation sample,
source code, tests, documentation, original license notices and saved research results.

```bash
docker build --platform linux/amd64 --provenance=false --sbom=false -t codeswitch-captions:submission .
docker image inspect codeswitch-captions:submission --format '{{.Size}}'
```

On this Windows computer Docker Engine is installed in `DSAI456-Docker`, a dedicated WSL 2
Linux distribution on D:. Use `wsl -d DSAI456-Docker -- docker` before Docker commands, or run
`wsl -d DSAI456-Docker` and use Docker inside that shell. If the daemon is stopped, start it
with `wsl -d DSAI456-Docker -- dockerd` in a separate terminal.

### Grade-style verification

The commands below run in Linux or WSL. Use an empty or mounted sample directory, and make
`sample_out` writable for the container user.

```bash
mkdir -p sample_data sample_out
chmod 777 sample_out
cp data/demo_samples/arzen_dev_sample.wav sample_data/

IMAGE=codeswitch-captions:submission
docker run --rm -d --name codeswitch-webtest -p 127.0.0.1:7860:7860 \
  --read-only --tmpfs /tmp:rw,size=2g,exec,mode=1777 \
  --cap-drop ALL --security-opt no-new-privileges --memory 8g --cpus 4 \
  -v "$PWD/sample_data":/data:ro -v "$PWD/sample_out":/out:rw "$IMAGE"

curl -fsS -o /dev/null -w 'health: %{http_code}\n' http://127.0.0.1:7860/
docker exec codeswitch-webtest python -B /app/scripts/verify_docker.py
docker logs codeswitch-webtest
docker stop codeswitch-webtest
```

Allow the server time to start before checking the health path. Open `http://127.0.0.1:7860/`
in a browser. If another application uses port 7860 on the host, publish `127.0.0.1:7861:7860`
and open port 7861. For offline verification replace the published-port option with
`--network none` and use an empty `sample_data` directory. The internal smoke test uses loopback.

The smoke test checks CPU transcription, caption search, TXT/SRT downloads, non-root execution,
license attribution and recomputes both sets of WER/CER/language scores from the 1,470 saved
predictions. The complete held-out audio evaluation was already performed on GPU during the
experiment. The grading web app shows its saved results and performs new inference on uploaded
or mounted audio. Full-corpus audio inference would take longer than five minutes on CPU.

Each transcription writes TXT, SRT and JSON into `/out/caption_*/`. Saved baseline and fine-tuned
metrics, predictions, training history, plots, error analysis and attribution are copied to
`/out/results/`. There is no training or model download at grading time.

## Metadata form

| Field | Project information |
|---|---|
| Group number | `gNN` (confirm from the Moodle group list) |
| Team members (name, ID) | Jana Kadry (202301692), Riham Fouad (202202188), Khaled Walid Elshamy (202202143) |
| Project title | CodeSwitch Captions — Accurate Captions for Egyptian Arabic–English Code-Switched Lectures |
| Image owner (GitHub username) | Team to nominate |
| Full image name | `ghcr.io/<owner>/proj-gNN:submission` |
| Digest | Record the SHA-256 digest returned by the registry push |
| Project kind | `web` |
| Port | 7860 |
| Health path | `/` |
| Login credentials | None |
| GPU needed | No |
| Expected runtime | Web server starts within 120 seconds. A 9.4-second sample transcribes in approximately 4–6 seconds of CPU inference, after initial model load. |
| `batch-net` justification | n/a |
| Hardware used for training | NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), 3 epochs, 27 min 8 s wall-clock |
| What to look at, and what lands in `/out` | Transcripts and timestamped captions; the evaluation tab shows held-out WER 46.04% versus 98.71% for the baseline. All saved research outputs are under `/out/results/`; individual transcripts, subtitles and JSON are under `/out/caption_*/`. |
| What to try | See the four actions below. |
| AI assistance disclosure | Codex assisted with evaluation metrics, model training and evaluation code, error analysis, UI implementation, Docker configuration, documentation, and drafting the final report and slides. The team reviews and verifies the submitted work. |

### What to try

1. Press **Load ArzEn validation sample**, or select an audio file under **Audio in mounted dataset** and press **Load selected audio**.
2. Press **Generate captions** and inspect the transcript, timestamped rows and CPU status.
3. Enter `algorithm` in **Find in captions** for the included sample, then download the TXT and SRT files.
4. Open **Evaluation results** to see the five comparison metrics, training curve and error breakdown.

## Publish privately to GHCR

Use the group number from Moodle (`g` plus two digits) and the nominated owner's lowercase
GitHub username. The owner creates a classic personal access token with `write:packages` and an
expiry after the demo. Use https://github.com/settings/tokens/new?scopes=write:packages to select
the package scope without repository access. Keep the token outside the project and use Docker's
password-stdin login. These commands are publication instructions for the nominated owner.

```bash
# Replace both values with the confirmed metadata.
OWNER=your-lowercase-github-username
GROUP=gNN
IMAGE=ghcr.io/$OWNER/proj-$GROUP:submission
cat ~/ghcr_token.txt | docker login ghcr.io -u "$OWNER" --password-stdin
docker tag codeswitch-captions:submission "$IMAGE"
docker push "$IMAGE"
```

Record the returned digest (`sha256:...`). In GitHub Packages, confirm visibility is **Private**.
Under **Manage access**, invite the course teaching account with **Read** access, reload the page,
and verify the entry. Keep the package and its digest available until marks are published.

Re-pull the immutable registry reference and repeat the grade-style verification above with
`IMAGE` set to this reference:

```bash
DIGEST=sha256:the-returned-registry-digest
IMAGE=ghcr.io/$OWNER/proj-$GROUP@$DIGEST
docker pull "$IMAGE"
```

For Moodle, include the exact private image link, pull/run commands, final report, slides and
an authentic mentor comment. The final report and presentation PDFs are in `reports/submission/`.
The registry link/digest, group number, designated owner, teaching account and real mentor comment
must be supplied by the team. The final metadata form and complete Moodle PDF can be finalized
once those items are available.

## Verification record

The local image, archive checksum, final smoke-test logs and reproduced outputs are saved under
`data/submission_verification/`. The archive can be restored using
`docker load -i data/submission_verification/codeswitch-captions.tar`. The local image ID is
recorded in `image.txt`. The registry digest is obtained from GHCR after publication.
