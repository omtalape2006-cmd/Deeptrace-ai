"""Verify current Studio image and video uploads with local Chrome."""

import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


def wait_for_health(url, server):
    for _ in range(100):
        if server.poll() is not None:
            raise RuntimeError("Streamlit stopped during startup")
        try:
            with urlopen(url + "/_stcore/health", timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError("Streamlit startup timed out")


def verify(page, args):
    sidebar = page.locator('[data-testid="stSidebar"]')
    expect(sidebar.get_by_text("Review Demo", exact=True)).to_have_count(0)
    result = {}
    for media, tab, source in (
        ("Image", "Image Detection", args.image),
        ("Video", "Video Forensics", args.video),
    ):
        sidebar.get_by_text(tab, exact=True).click()
        expect(page.get_by_role("heading", name=tab, exact=True)).to_be_visible(
            timeout=60000
        )
        page.locator('input[type="file"]').set_input_files(str(source))
        if media == "Video" and args.video_variant:
            page.get_by_role("combobox", name="Checkpoint").click()
            page.get_by_role("option").filter(has_text=args.video_variant).click()
        action = page.get_by_role("button", name=f"Analyze {media.lower()}", exact=True)
        expect(action).to_be_enabled(timeout=30000)
        action.click()
        expect(page.get_by_role("heading", name="Analysis results")).to_be_visible(
            timeout=60000
        )
        verdict = page.locator(".dt-verdict span")
        expect(verdict).to_be_visible()
        expected = (
            {"REAL", "AI GENERATED", "MANIPULATED"}
            if media == "Image"
            else {"REAL", "FAKE"}
        )
        assert verdict.inner_text() in expected
        expect(page.get_by_text("Grad-CAM available", exact=True)).to_be_visible()
        result[media] = verdict.inner_text()
        if media == "Video":
            expect(
                page.get_by_role("heading", name="Sampled frame timeline")
            ).to_be_visible()
        page.screenshot(path=args.output / f"{media.lower()}.png")
        if media == "Image":
            page.locator('input[type="file"]').set_input_files(
                {"name": "corrupt.png", "mimeType": "image/png", "buffer": b"invalid"}
            )
            expect(
                page.get_by_role("alert").get_by_text(
                    "Corrupt or unsafe image", exact=False
                )
            ).to_be_visible()
            expect(page.locator(".dt-verdict")).to_have_count(0)
    sidebar.get_by_text("Analysis Reports", exact=True).click()
    for fmt in ("HTML", "JSON"):
        with page.expect_download() as event:
            page.get_by_text(f"Download {fmt} report", exact=True).click()
        download = event.value
        download.save_as(args.output / download.suggested_filename)
    report = json.loads((args.output / "deeptrace-analysis.json").read_text())
    assert report["media"] == "Video" and report["models"][0]["frame_scores"]
    defaults_path = (
        Path(__file__).resolve().parents[1] / "configs" / "inference-defaults.json"
    )
    preferred = json.loads(defaults_path.read_text())["Video"]
    model = report["models"][0]
    if args.video_variant:
        assert Path(model["checkpoint"]).parent.parent.name == args.video_variant
        assert model["evaluation_note"]
    else:
        assert model["checkpoint"] == preferred["checkpoint"]
        assert model["evaluation_note"] == preferred["evaluation_note"]
    return {
        "status": "passed",
        "verdicts": result,
        "video_checkpoint": report["models"][0]["checkpoint"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("image", "video", "output"):
        parser.add_argument(
            "--" + argument, type=lambda value: Path(value).resolve(), required=True
        )
    parser.add_argument(
        "--video-variant", help="Select a named checkpoint run for the upload check"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    project = Path(__file__).resolve().parents[1]
    with socket.socket() as socket_probe:
        socket_probe.bind(("127.0.0.1", 0))
        port = socket_probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(prefix="deeptrace-studio-") as artifacts:
        env = dict(
            os.environ, DEEPTRACE_UI_OUTPUT_ROOT=artifacts, DEEPTRACE_LEGACY_UI="0"
        )
        env.pop("PYTHONPATH", None)
        with (
            (args.output / "streamlit.log").open("w") as log,
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    "app.py",
                    f"--server.port={port}",
                ],
                cwd=project,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            ) as server,
        ):
            try:
                wait_for_health(url, server)
                with sync_playwright() as playwright:
                    chrome = shutil.which("google-chrome") or shutil.which("chromium")
                    browser = playwright.chromium.launch(
                        executable_path=chrome, headless=True
                    )
                    page = browser.new_page(viewport={"width": 1320, "height": 1050})
                    try:
                        page.goto(url)
                        page.get_by_role(
                            "heading", name="DeepTrace AI", exact=True
                        ).wait_for(timeout=90000)
                        result = verify(page, args)
                    except Exception:
                        page.screenshot(path=args.output / "failure.png")
                        raise
                    finally:
                        browser.close()
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
    (args.output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
