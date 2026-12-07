"""Real documentation staging/ZIP checks; not Windows EXE acceptance."""
import hashlib
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

import pytest

from conftest import ROOT
from scripts.package_windows_docs import SRS_REFERENCES, local_targets, stage_srs_docs


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_repository_readme_and_srs_links_and_anchors():
    for name in ("README.md", "docs/SRS.md"):
        document = ROOT / name
        assert local_targets(document, ROOT)
        for value in re.findall(r"\]\(([^)\s]+)\)", document.read_text(encoding="utf-8")):
            url = urlsplit(value)
            if url.scheme or url.netloc or not url.fragment:
                continue
            target = (document.parent / unquote(url.path)).resolve() if url.path else document
            # GitHub's generated heading anchors for these Markdown documents.
            headings = re.findall(r"^#{1,6}\s+(.+)$", target.read_text(encoding="utf-8"), re.M)
            slugs = {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}
            assert unquote(url.fragment) in slugs, f"{name}: {value}"


@pytest.fixture
def packaged_docs(tmp_path):
    destination = tmp_path / "GalleryFL-Aggregator"
    # Execute the very same module/CLI as the Windows workflow on real files.
    completed = subprocess.run(
        [sys.executable, "-m", "scripts.package_windows_docs", "--destination", str(destination)],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert "Validated 10 packaged SRS links" in completed.stdout
    return destination


def test_all_ten_packaged_srs_references_exist_and_match_source(packaged_docs):
    assert len(SRS_REFERENCES) == 10
    targets = local_targets(packaged_docs / "docs/SRS.md", packaged_docs)
    assert {path.relative_to(packaged_docs).as_posix() for path in targets} == set(SRS_REFERENCES)
    assert digest(packaged_docs / "docs/SRS.md") == digest(ROOT / "docs/SRS.md")
    for name in SRS_REFERENCES:
        assert digest(packaged_docs / name) == digest(ROOT / name), name
    # Only the selected read-only references, not all experiment/model data.
    copied = {path.relative_to(packaged_docs).as_posix() for path in packaged_docs.rglob("*") if path.is_file()}
    references = {name for name in copied if not name.startswith("docs/")}
    assert references == set(SRS_REFERENCES)
    assert all(not name.endswith((".npz", ".npy", ".tflite", ".zip")) for name in copied)
    for image in (ROOT / "docs/assets").iterdir():
        if image.is_file():
            assert digest(packaged_docs / "docs/assets" / image.name) == digest(image)


def test_staged_document_links_survive_zip_round_trip(packaged_docs, tmp_path):
    archive = tmp_path / "documentation-subset.zip"
    with ZipFile(archive, "w") as package:
        for path in packaged_docs.rglob("*"):
            if path.is_file():
                package.write(path, path.relative_to(packaged_docs))
    extracted = tmp_path / "extracted"
    with ZipFile(archive) as package:
        package.extractall(extracted)
    targets = local_targets(extracted / "docs/SRS.md", extracted)
    assert len(targets) == 10
    for name in SRS_REFERENCES:
        assert digest(extracted / name) == digest(ROOT / name)


def test_missing_packaged_reference_is_not_silently_accepted(packaged_docs):
    (packaged_docs / SRS_REFERENCES[0]).unlink()
    with pytest.raises(FileNotFoundError, match="Broken documentation link"):
        local_targets(packaged_docs / "docs/SRS.md", packaged_docs)


def test_new_srs_reference_requires_explicit_packaging_review(tmp_path):
    source = tmp_path / "source"
    stage_srs_docs(source)
    with (source / "docs/SRS.md").open("a", encoding="utf-8") as stream:
        stream.write("\n[Additional fixture reference](../new-reference.txt)\n")
    (source / "new-reference.txt").write_text("test-only reference", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Broken documentation link"):
        stage_srs_docs(tmp_path / "package", source=source)


def test_document_links_cannot_escape_package(tmp_path):
    document = tmp_path / "docs/SRS.md"
    document.parent.mkdir()
    document.write_text("[Escaping fixture](../../outside.txt)", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes package"):
        local_targets(document, tmp_path)


def test_windows_workflow_uses_validated_documentation_stage():
    workflow = (ROOT / ".github/workflows/build-windows-aggregator.yml").read_text()
    assert 'python -m scripts.package_windows_docs --destination "dist/GalleryFL-Aggregator"' in workflow
    assert 'if ($LASTEXITCODE -ne 0) { throw "Packaged SRS link validation failed" }' in workflow
    assert workflow.index("scripts.package_windows_docs") < workflow.index("Generate internal checksums")
