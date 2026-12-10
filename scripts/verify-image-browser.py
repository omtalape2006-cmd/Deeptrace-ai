"""Launch an isolated app and verify real image upload/inference with local Chrome."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    out = args.output.resolve()
    if out.exists():
        raise ValueError("Use a fresh verification directory.")
    out.mkdir(parents=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["DEEPTRACE_UI_OUTPUT_ROOT"] = str(out / "video-web")
    env["DEEPTRACE_LEGACY_UI"] = "1"
    url = f"http://127.0.0.1:{port}"
    with (out / "streamlit.log").open("w") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "app.py",
                f"--server.port={port}",
                "--server.headless=true",
            ],
            cwd=project,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(100):
                try:
                    with urlopen(url + "/_stcore/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.2)
            else:
                raise RuntimeError("Streamlit health timeout")
            from playwright.sync_api import sync_playwright, expect

            with sync_playwright() as p:
                browser = p.chromium.launch(
                    executable_path=shutil.which("google-chrome")
                    or shutil.which("chromium"),
                    headless=True,
                    args=["--no-sandbox"],
                )
                page = browser.new_page(viewport={"width": 1360, "height": 1100})
                page.goto(url)
                page.get_by_role("heading", name="Overview", exact=True).wait_for(
                    timeout=60000
                )
                page.locator('[data-testid="stSidebar"]').get_by_text(
                    "Image Detection", exact=True
                ).click()
                page.get_by_role(
                    "heading", name="DeepTrace AI — Image Detection", exact=True
                ).wait_for(timeout=30000)
                page.locator("input[type=file]").set_input_files(
                    str(args.image.resolve())
                )
                button = page.get_by_role("button", name="Analyze Image", exact=True)
                expect(button).to_be_enabled(timeout=30000)
                button.click()
                expect(page.get_by_text("Grad-CAM overlay", exact=True)).to_be_visible(
                    timeout=60000
                )
                expect(page.get_by_text("Grad-CAM heatmap", exact=True)).to_be_visible()
                expect(page.locator('[data-testid="stDataFrame"]')).to_be_visible()
                assert page.locator('[data-testid="stImage"]').count() == 4
                assert (
                    "Model predicts the image is" in page.locator("body").inner_text()
                )
                assert "not sufficiently validated" in page.locator("body").inner_text()
                page.screenshot(path=str(out / "image-prediction.png"), full_page=True)
                # Invalid same-extension upload must clear the visible prediction.
                page.locator("input[type=file]").set_input_files(
                    {
                        "name": "corrupt.png",
                        "mimeType": "image/png",
                        "buffer": b"invalid image",
                    }
                )
                expect(
                    page.get_by_text("Corrupt or unsafe image:", exact=False)
                ).to_be_visible(timeout=30000)
                assert page.locator('[data-testid="stDataFrame"]').count() == 0
                # Switch to video and exercise existing actual video preprocessing.
                page.locator('[data-testid="stSidebar"]').get_by_text(
                    "Video Detection", exact=True
                ).click()
                page.get_by_role(
                    "button", name="Start Video Analysis", exact=True
                ).click()
                page.get_by_role("heading", name="Video Analysis", exact=True).wait_for(
                    timeout=30000
                )
                video = project / "outputs/phase1-review-final/synthetic_demo.avi"
                page.locator("input[type=file]").set_input_files(str(video))
                expect(
                    page.get_by_role("heading", name=video.name, exact=True)
                ).to_be_visible(timeout=30000)
                expect(
                    page.get_by_role("button", name="Analyze Video", exact=True)
                ).to_be_enabled(timeout=30000)
                page.get_by_role("button", name="Analyze Video", exact=True).click()
                expect(
                    page.get_by_text("Video preprocessing complete", exact=True)
                ).to_be_visible(timeout=60000)
                reports = list((out / "video-web").rglob("analysis_report.json"))
                assert len(reports) == 1
                report = json.loads(reports[0].read_text())
                assert report["extracted_frames"] == 16
                assert report["cnn"]["status"] == "executed"
                assert report["cnn"]["checkpoint_provenance"] == "research"
                assert (
                    "Model predicts the video is" in page.locator("body").inner_text()
                )
                page.screenshot(path=str(out / "video-regression.png"), full_page=True)
                browser.close()
            result = {
                "status": "passed",
                "checks": [
                    "Streamlit health",
                    "real browser image upload",
                    "trained model inference",
                    "three-class table rendered",
                    "original/crop/heatmap/overlay",
                    "limited-validation warning",
                    "corrupt image rejected and previous result hidden",
                    "switch to video",
                    "actual video upload/preprocessing (16 frames)",
                    "trained video REAL/FAKE verdict",
                    "image REAL/FAKE verdict",
                ],
                "image_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
            }
            (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result, indent=2))
        except Exception:
            if "page" in locals():
                try:
                    page.screenshot(path=str(out / "failure.png"), full_page=True)
                except Exception:
                    pass
            raise
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    main()
