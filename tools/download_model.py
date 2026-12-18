"""Pre-download the GLiNER2 model into the image so the first request needs no network.

Mirrors DCC-BS/bentoml-faster-whisper's build-stage model baking. Runs in the
build stage and writes into $HF_HOME so the runtime stage can COPY it over.

The model is fetched at a pinned commit (GLINER_MODEL_REVISION), so the image
always holds the files the model SBOM names. The runtime loads the model by
repository name, which the Hub cache resolves through refs/main; a download at
a commit hash does not write that ref, so it is written here.
"""

import os
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = os.environ.get("GLINER_MODEL", "fastino/gliner2-base-v1")
REVISION = os.environ["GLINER_MODEL_REVISION"]

snapshot = Path(snapshot_download(repo_id=REPO, revision=REVISION))
refs = snapshot.parents[1] / "refs"
refs.mkdir(exist_ok=True)
(refs / "main").write_text(REVISION)
