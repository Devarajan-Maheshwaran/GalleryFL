#!/usr/bin/env python3
"""Stage the SRS and its small read-only reference subset in a Windows package.

This does not build or execute the Windows application. Do not copy whole source,
research-result or cache directories into the runtime package.
"""
import argparse
from pathlib import Path
import re
import shutil
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SRS_REFERENCES = (
    "results/architecture_audit_v1/verification.json",
    "results/architecture_audit_v1/tests.xml",
    "results/architecture_audit_v1/kotlin_core.json",
    "results/architecture_audit_v1/backbone_smoke.json",
    "results/architecture_audit_v1/artifact_evaluation.json",
    "results/bofl_multiseed_v1/summary.csv",
    "results/bofl_multiseed_v1/per_client.csv",
    "results/bofl_multiseed_v1/per_seed.csv",
    "experiments/bofl_multiseed.py",
    "results/bofl_multiseed_v1/manifest.json",
)


def local_targets(document: Path, root: Path) -> list[Path]:
    """Resolve Markdown file/image links without permitting a package escape."""
    root = root.resolve()
    targets = []
    for value in re.findall(r"\]\(([^)\s]+)\)", document.read_text(encoding="utf-8")):
        url = urlsplit(value)
        if url.scheme or url.netloc or not url.path:
            continue
        target = (document.parent / unquote(url.path)).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Documentation link escapes package: {value}")
        if not target.is_file():
            raise FileNotFoundError(f"Broken documentation link in {document.name}: {value}")
        targets.append(target)
    return targets


def stage_srs_docs(destination: Path, source: Path = ROOT) -> list[Path]:
    destination = destination.resolve()
    docs = destination / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / "docs/SRS.md", docs / "SRS.md")
    shutil.copytree(source / "docs/assets", docs / "assets", dirs_exist_ok=True)
    for relative in SRS_REFERENCES:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
    targets = local_targets(docs / "SRS.md", destination)
    expected = {destination / name for name in SRS_REFERENCES}
    if set(targets) != expected:
        raise ValueError("SRS references changed; review the explicit packaged reference list")
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    targets = stage_srs_docs(args.destination)
    print(f"Validated {len(targets)} packaged SRS links:")
    for target in targets:
        print(target.relative_to(args.destination.resolve()).as_posix())


if __name__ == "__main__":
    main()
