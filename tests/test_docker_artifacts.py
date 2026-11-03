from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_docker_artifacts_are_offline_and_license_scoped():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    entrypoint = (ROOT / "docker" / "entrypoint.sh").read_text(encoding="utf-8")
    checker = (ROOT / "scripts" / "check_docker_reproducibility.sh").read_text(encoding="utf-8")
    assert "HF_HUB_OFFLINE=1" in dockerfile
    assert "TRANSFORMERS_OFFLINE=1" in dockerfile
    assert "--network none" in checker
    assert "--dataset-root" in entrypoint
    assert "dataset is missing" in entrypoint
    assert "COPY models /app/models" in dockerfile
    assert "COPY train+public_test/public_test/zaic_tools /app/zaic_tools" in dockerfile
    gipformer_readme = ROOT / "models/gipformer1.5-68M-rnnt/README.md"
    qwen_readme = ROOT / "models/Qwen3.5-4B/README.md"
    if not gipformer_readme.is_file() or not qwen_readme.is_file():
        pytest.skip("optional model assets are not present in this checkout")
    assert "license: mit" in gipformer_readme.read_text(encoding="utf-8").lower()
    assert "license: apache-2.0" in qwen_readme.read_text(encoding="utf-8").lower()
