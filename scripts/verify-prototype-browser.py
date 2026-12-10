"""Real local-browser verification. Requires running app and optional Playwright."""

from pathlib import Path
import json
import time
import shutil
from playwright.sync_api import sync_playwright, expect

PROJECT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT / "outputs/prototype-browser-verification"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
VIDEO = PROJECT / "outputs/phase1-review-final/synthetic_demo.avi"
URL = "http://127.0.0.1:8501"


def navigate(page, section):
    page.locator('[data-testid="stSidebar"]').get_by_text(section, exact=True).click()
    page.get_by_role("heading", name=section, exact=True).wait_for(timeout=30000)


with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=shutil.which("google-chrome") or shutil.which("chromium"),
        headless=True,
        args=["--no-sandbox"],
    )
    context = browser.new_context(
        viewport={"width": 1440, "height": 1000}, accept_downloads=True
    )
    page = context.new_page()
    page.goto(URL)
    page.get_by_role("heading", name="Research prototype overview").wait_for(
        timeout=30000
    )
    page.screenshot(path=str(ARTIFACTS / "overview.png"), full_page=True)
    assert "Compatible research checkpoints" in page.locator("body").inner_text()
    page.get_by_role("button", name="Start Video Analysis", exact=True).click()
    page.get_by_role("heading", name="Video Analysis", exact=True).wait_for()
    before = set((PROJECT / "outputs/web").rglob("analysis_report.json"))
    page.locator("input[type=file]").set_input_files(str(VIDEO))
    expect(page.get_by_role("heading", name=VIDEO.name, exact=True)).to_be_visible(
        timeout=30000
    )
    expect(page.get_by_role("button", name="Analyze Video", exact=True)).to_be_enabled()
    assert "4.00s" in page.locator("body").inner_text()
    page.get_by_role("button", name="Analyze Video", exact=True).click()
    expect(page.get_by_text("Video preprocessing complete", exact=True)).to_be_visible(
        timeout=30000
    )
    new = set((PROJECT / "outputs/web").rglob("analysis_report.json")) - before
    assert len(new) == 1, new
    analysis_report = new.pop()
    analysis = json.loads(analysis_report.read_text())
    assert analysis["extracted_frames"] == 16
    assert analysis["tensor_shape"] == [16, 3, 224, 224]
    assert analysis["cnn"]["status"] == "not_executed"
    assert analysis["mode"] == "Prototype demonstration"
    sequence = analysis_report.parent / "prepared/sequence.npz"
    timestamp = sequence.stat().st_mtime_ns
    page.screenshot(path=str(ARTIFACTS / "video-analysis.png"), full_page=True)
    with page.expect_download() as download:
        page.get_by_role("button", name="Download HTML report", exact=True).click()
    download.value.save_as(str(ARTIFACTS / "downloaded-analysis.html"))
    assert (ARTIFACTS / "downloaded-analysis.html").read_text().count(
        "data:image/png;base64,"
    ) == 16
    navigate(page, "Extracted Frames")
    expect(page.get_by_text("Frame 0 · 0.000s", exact=True)).to_be_visible(
        timeout=30000
    )
    expect(page.get_by_text("Frame 47 · 3.917s", exact=True)).to_be_visible()
    assert page.locator('[data-testid="stImage"]').count() == 16
    page.screenshot(path=str(ARTIFACTS / "extracted-frames.png"), full_page=True)
    assert sequence.stat().st_mtime_ns == timestamp
    navigate(page, "CNN Model")
    page.get_by_role("button", name="Run fixture CNN test", exact=True).click()
    expect(
        page.get_by_text("Actual fixture CNN forward pass complete", exact=True)
    ).to_be_visible(timeout=30000)
    assert "SOFTWARE DEMONSTRATION ONLY" in page.locator("body").inner_text()
    assert "not a deepfake probability" in page.locator("body").inner_text()
    assert (
        "Separate generated fixture; not the uploaded video"
        in page.locator("body").inner_text()
    )
    page.screenshot(path=str(ARTIFACTS / "cnn-fixture-test.png"), full_page=True)
    fixtures = [
        path
        for path in (PROJECT / "outputs/web").rglob("analysis_report.json")
        if "/fixture-" in str(path) and "/session" not in str(path)
    ]
    fixture = max(fixtures, key=lambda path: path.stat().st_mtime_ns)
    fixture_report = json.loads(fixture.read_text())
    assert fixture_report["cnn"]["checkpoint_provenance"] == "synthetic_software_test"
    assert fixture_report["video"]["sha256"] != analysis["video"]["sha256"]
    navigate(page, "Research Architecture")
    page.locator('[data-testid="stGraphVizChart"]').wait_for(timeout=30000)
    expect(page.locator('[data-testid="stGraphVizChart"] svg')).to_be_visible(
        timeout=30000
    )
    page.screenshot(path=str(ARTIFACTS / "research-architecture.png"), full_page=True)
    navigate(page, "Implementation Status")
    page.locator('[data-testid="stDataFrame"]').wait_for(timeout=30000)
    assert "operation_failed" not in page.locator("body").inner_text()
    page.screenshot(path=str(ARTIFACTS / "implementation-status.png"), full_page=True)
    isolated = browser.new_context(viewport={"width": 1280, "height": 900})
    other = isolated.new_page()
    other.goto(URL)
    expect(
        other.get_by_text(
            "No analysis has been performed in this browser session. Upload a video to create actual results.",
            exact=True,
        )
    ).to_be_visible(timeout=30000)
    isolated.close()
    navigate(page, "Video Analysis")
    bad = ARTIFACTS / "invalid.avi"
    bad.write_bytes(b"this is not a video")
    page.locator("input[type=file]").set_input_files(str(bad))
    expect(
        page.get_by_text("Cannot open video with the installed decoder", exact=True)
    ).to_be_visible(timeout=30000)
    expect(
        page.get_by_role("button", name="Analyze Video", exact=True)
    ).to_be_disabled()
    page.screenshot(path=str(ARTIFACTS / "invalid-upload.png"), full_page=True)
    assert sequence.stat().st_mtime_ns == timestamp
    report = {
        "status": "passed",
        "url": URL,
        "browser": "Google Chrome headless via Playwright",
        "checks": [
            "application startup",
            "six-page navigation",
            "actual video upload",
            "actual metadata",
            "Analyze button preprocessing",
            "16 chronological frames and tensor",
            "self-contained report download",
            "no rerender reprocessing",
            "actual optimized fixture CNN execution",
            "research/prototype separation",
            "cross-session isolation",
            "invalid upload handled",
        ],
        "analysis_report": str(analysis_report.relative_to(PROJECT)),
        "fixture_report": str(fixture.relative_to(PROJECT)),
        "research_inference": "not exercised: no legitimate research checkpoint",
        "screenshots": [path.name for path in ARTIFACTS.glob("*.png")],
    }
    (ARTIFACTS / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    browser.close()
