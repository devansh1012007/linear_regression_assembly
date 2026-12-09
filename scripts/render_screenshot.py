#!/usr/bin/env python3
"""Render real asm-ols CLI output into a README screenshot."""
from __future__ import annotations
import html
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

def main() -> None:
    if len(sys.argv)!=5: raise SystemExit("usage: render_screenshot.py TITLE COMMAND TEXT_FILE OUTPUT_PNG")
    title, command, text_path, image_path=sys.argv[1:]
    output=Path(text_path).read_text(encoding="utf-8").strip()
    doc=f"""<!doctype html><html><head><meta charset="utf-8"><style>
    *{{box-sizing:border-box}}body{{margin:0;padding:42px;background:#f3f5f9;font-family:Inter,system-ui,sans-serif;color:#e5e7eb}}
    main{{max-width:1240px;margin:auto;border-radius:14px;overflow:hidden;border:1px solid #303746;background:#111827;box-shadow:0 28px 80px #0f172a33}}
    header{{padding:18px 22px;background:#1f2937;border-bottom:1px solid #374151;color:#cbd5e1;font-size:14px}}
    .dots{{letter-spacing:8px;color:#9ca3af;margin-right:12px}}section{{padding:28px 32px 34px}}
    .cmd{{color:#93c5fd;font:600 15px ui-monospace,monospace;margin-bottom:18px}}
    pre{{margin:0;white-space:pre-wrap;overflow-wrap:anywhere;color:#e5e7eb;font:15px/1.72 ui-monospace,monospace}}
    footer{{margin-top:24px;color:#9ca3af;font-size:12px}}</style></head><body><main>
    <header><span class="dots">● ● ●</span>{html.escape(title)}</header><section>
    <div class="cmd">$ {html.escape(command)}</div><pre>{html.escape(output)}</pre>
    <footer>Output captured from the built asm-ols executable in CI.</footer></section></main></body></html>"""
    out=Path(image_path); out.parent.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as p:
        browser=p.chromium.launch()
        page=browser.new_page(viewport={"width":1440,"height":1050},device_scale_factor=1)
        page.set_content(doc,wait_until="load")
        page.screenshot(path=str(out),full_page=True)
        browser.close()

if __name__=="__main__": main()
