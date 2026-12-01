#!/usr/bin/env python3
"""Generate the verification index and small badge from actual saved logs.

Importing this module does not read reports or write files. Run it explicitly
from the repository root after the Python, image and JVM checks have finished.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def summarize(results: Path) -> dict:
    root = ET.parse(results / "tests.xml").getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    counts = {key: sum(int(s.get(key, 0)) for s in suites)
              for key in ("tests", "failures", "errors", "skipped")}
    kotlin = json.loads((results / "kotlin_core.json").read_text())
    smoke = json.loads((results / "backbone_smoke.json").read_text())
    artifacts = json.loads((results / "artifact_evaluation.json").read_text())
    from experiments.bofl_plots import read_bundle
    _, bofl = read_bundle(results / "bofl_ablation_metrics.csv", results / "bofl_trace.json")
    replay_cases = [case for case in root.iter("testcase")
                    if case.get("name") == "test_default_cli_reproduces_committed_csv_and_generates_trace_based_figures"]
    replay_passed = len(replay_cases) == 1 and not any(replay_cases[0].find(tag) is not None
                                                       for tag in ("failure", "error", "skipped"))
    bofl_current = (bofl["dataset"]["cache_sha256"] == artifacts["cache_sha256"]
                    and all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected
                            for name, expected in bofl["source_sha256"].items()))
    passed = (counts["tests"] > counts["skipped"] and counts["failures"] == counts["errors"] == 0
              and kotlin["passed"] and smoke["repeated_inference_max_abs_error"] <= 1e-6
              and replay_passed and bofl_current)
    code_files = set()
    for directory in (ROOT / "server", ROOT / "experiments", ROOT / "scripts", ROOT / "tests",
                      ROOT / "android/app/src/main/java"):
        code_files.update(path for path in directory.rglob("*") if path.is_file()
                          and path.suffix in {".py", ".kt", ".js", ".html", ".css"})
    digest = hashlib.sha256()
    for path in sorted(code_files):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(b"\0" + path.read_bytes() + b"\0")
    return {
        "command": "python -m scripts.summarize_checks",
        "source_tree_sha256": digest.hexdigest(),
        "source_fingerprint_scope": "Paths and bytes of .py/.kt/.js/.html/.css under server, experiments, scripts, tests and Android main/java; model hashes recorded separately",
        "schema_version": 1, "passed": bool(passed), "python_tests": counts,
        "python_test_seconds": sum(float(s.get("time", 0)) for s in suites),
        "python_version": platform.python_version(),
        "kotlin_jvm_core_passed": kotlin["passed"], "public_real_image_smoke_count": smoke["num_images"],
        "backbone_sha256": artifacts["backbone_sha256"],
        "android_apk_built": False, "android_device_tested": False,
        "windows_executable_rebuilt_or_executed": False,
        "new_gallery_accuracy_gain_established": False,
        "bofl_reproduction_test_passed": replay_passed,
        "bofl_reference_matches_current_implementation": bofl_current,
        "bofl_scope": "Controlled cached-feature classifier, not Android LoRA, privacy certification or a robustness success criterion",
        "evidence": ["tests.xml", "kotlin_core.json", "backbone_smoke.json", "artifact_evaluation.json",
                     "bofl_ablation_metrics.csv", "bofl_trace.json"],
        "scope": "CPU Python, cached-feature BOFL replay, real LiteRT inference, REST/WebSocket integration, Kotlin/JVM math/codec and syntax; not phone acceptance",
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    results = ROOT / "results"
    report = summarize(results)
    (results / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    passed = report["passed"]
    label = "Python + JVM + BOFL replay" if passed else "checks need attention"
    color = "#166534" if passed else "#991b1b"
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="302" height="24" role="img" aria-label="Verification: {label}">
<title>Verification: {label}. Android APK/device and Windows binary not tested.</title>
<rect width="302" height="24" rx="4" fill="{color}"/>
<path d="M4 0h90v24H4a4 4 0 0 1-4-4V4a4 4 0 0 1 4-4" fill="#334155"/>
<g font-family="Verdana,Arial,sans-serif" font-size="11" fill="white" text-anchor="middle">
<text x="47" y="16">CPU checks</text><text x="198" y="16">{label}</text></g></svg>
'''
    (results / "checks.svg").write_text(svg, encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
