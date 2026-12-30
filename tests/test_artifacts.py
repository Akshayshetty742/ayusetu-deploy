"""Verify all packaged artifacts exist and match SHA-256 checksums in manifest.json."""

import hashlib
import json
from pathlib import Path

from backend.config import ARTIFACTS_DIR, MANIFEST_PATH


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def test_manifest_and_artifact_checksums():
    assert MANIFEST_PATH.is_file(), f"Missing manifest: {MANIFEST_PATH}"
    with open(MANIFEST_PATH, "r", encoding="utf-8-sig") as f:
        manifest = json.load(f)

    entries = manifest["artifacts"]
    assert len(entries) == 4
    filenames = {e["filename"] for e in entries}
    assert filenames == {
        "soft_voting_svm_rf_weak_label_research_v2.joblib",
        "random_forest_tuned_weak_label_research_v2.joblib",
        "training_config.json",
        "pose_landmarker_lite.task",
    }

    for entry in entries:
        fp = ARTIFACTS_DIR / entry["filename"]
        assert fp.is_file(), f"Missing artifact: {fp}"
        assert fp.stat().st_size == entry["size_bytes"]
        assert _sha256(fp) == entry["sha256"].lower()
        assert entry["verified_match"] is True
