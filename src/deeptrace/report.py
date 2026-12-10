"""Self-contained local report with relative extracted-frame references."""

from html import escape


def render_report(manifest):
    video = manifest["video"]
    cards = "".join(
        f'<figure><img src="{escape(frame["image"], quote=True)}" alt="Sampled frame {frame["frame_index"]}">'
        f'<figcaption>Frame {frame["frame_index"]} · {frame["timestamp_s"]:.3f}s</figcaption></figure>'
        for frame in manifest["frames"]
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DeepTrace AI — Phase 1 Output</title>
<style>
body{{margin:0;background:#0c1220;color:#e6eefb;font:16px system-ui,sans-serif}}main{{max-width:1100px;margin:auto;padding:32px}}
h1{{font-size:36px;margin-bottom:8px}}p{{line-height:1.6}}.badge{{color:#72e9b9;font-weight:700}}
.stats{{display:flex;gap:16px;flex-wrap:wrap;margin:24px 0}}.stat{{background:#182338;padding:18px;border-radius:12px;min-width:140px}}
.stat strong{{display:block;font-size:26px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px}}
figure{{margin:0;background:#182338;padding:10px;border-radius:12px}}img{{width:100%;border-radius:8px}}figcaption{{padding:8px 0;font-size:13px;color:#b7c7e0}}
a{{color:#89baff}}code{{overflow-wrap:anywhere}}.note{{border-left:3px solid #72e9b9;padding:12px 18px;background:#182338}}
</style></head><body><main><span class="badge">PHASE 1 · VIDEO PREPARATION COMPLETE</span>
<h1>DeepTrace AI</h1><p>Video preprocessing research prototype</p>
<div class="note">This output demonstrates video decoding and frame preparation. No trained deepfake detector is available yet; no real/fake prediction is made.</div>
<h2>{escape(video['filename'])}</h2>
<div class="stats"><div class="stat"><strong>{video['duration_s']:.2f}s</strong>Duration</div>
<div class="stat"><strong>{video['width']} × {video['height']}</strong>Source resolution</div>
<div class="stat"><strong>{manifest['valid_frames']}</strong>Valid sampled frames</div>
<div class="stat"><strong>{manifest['config']['image_size']} × {manifest['config']['image_size']}</strong>Prepared resolution</div></div>
<p>Mode: <b>{escape(manifest['config']['mode'])}</b> · Tensor: <code>{manifest['tensor_shape']}</code><br>
Normalization: RGB / 255 · Excluded sampled frames: {len(manifest['excluded_frames'])}<br>
Timestamps are nominal frame-index / FPS estimates; variable-frame-rate timing is not yet supported.</p>
<h2>Chronological sampled frames</h2><div class="grid">{cards}</div>
<h2>Saved artifacts</h2><p><a href="manifest.json">Manifest and provenance</a> · <a href="sequence.npz">Normalized sequence and mask</a></p>
<p>Source SHA-256: <code>{video['sha256']}</code></p>
</main></body></html>"""
