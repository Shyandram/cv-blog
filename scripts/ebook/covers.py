"""Draw the e-book covers: scripts/ebook/covers/<lang>-<course>.jpg (committed, so the site build needs no browser or CJK font).

Each cover shows one picture sampled from coarse blocks to full resolution, left to right, in the course's colour.
Needs NumPy, scikit-image, Pillow and Playwright from the project venv, and the packages in node_modules (fonts). Rerun it
after renaming a course:  .venv/bin/python scripts/ebook/covers.py   (CHROMIUM=/path/to/chrome to choose a browser)
"""
import base64
import io
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from skimage import data
from skimage.transform import resize

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("covers")
W, H = 1200, 1080
# Course colours of the light theme (src/styles/global.css, --t-<course>); the essays use the site's accent.
COLOURS = {
    "foundations": "#5f6e84", "image-processing": "#0d797b", "nlp": "#27713a", "pattern-recognition": "#4f46e5", "ml": "#97610b",
    "deep-learning": "#c72e62", "optimization": "#8553a8", "information-theory": "#a14526", "essays": "#365a8c",
}


def grey(image: np.ndarray) -> np.ndarray:
    a = image.astype(float)
    return a @ [0.299, 0.587, 0.114] if a.ndim == 3 else a


def crop(image: np.ndarray, top: float, left: float, height: float) -> np.ndarray:
    """A crop with the cover's aspect ratio; top, left and height are fractions of the image's size."""
    a = grey(image)
    h = round(a.shape[0] * height)
    w = min(round(h * W / H), a.shape[1])
    y, x = round(a.shape[0] * top), min(round(a.shape[1] * left), a.shape[1] - w)
    return a[y:y + h, x:x + w]


def decision() -> np.ndarray:
    """A smooth two-class score: a sum of Gaussian bumps with signs, as a small kernel classifier gives."""
    y, x = np.mgrid[0:1:270j, 0:1.11:300j]
    bumps = [(0.3, 0.3, 1), (0.55, 0.42, 1), (0.8, 0.3, 1), (0.35, 0.72, -1), (0.62, 0.86, -1), (0.9, 0.68, -1)]
    f = sum(s * np.exp(-((x - a) ** 2 + (y - b) ** 2) / 0.035) for a, b, s in bumps)
    return np.tanh(2.5 * f) + 0.25 * np.cos(14 * f)


def surface() -> np.ndarray:
    """Level sets of a two-minimum objective."""
    y, x = np.mgrid[-1.4:1.4:270j, -1.6:1.6:300j]
    f = (x ** 2 - 1) ** 2 + 1.6 * (y - 0.35 * x) ** 2
    return -np.log(f + 0.03) + 0.5 * np.cos(9 * np.log(f + 0.05))


def bits() -> np.ndarray:
    """Random bits whose entropy falls from the top (fair coin) to the bottom (almost always 0)."""
    rng = np.random.default_rng(7)
    p = np.linspace(0.5, 0.03, 54)[:, None]
    return np.kron((rng.random((54, 60)) < p).astype(float), np.ones((5, 5)))


PICTURES = {
    "foundations": lambda: crop(data.coffee(), 0.05, 0.22, 0.9),
    "image-processing": lambda: crop(data.camera(), 0.05, 0.12, 0.72),
    "nlp": lambda: crop(data.page(), 0.1, 0.03, 0.85),
    "pattern-recognition": lambda: crop(data.coins(), 0.02, 0.02, 0.72),
    "ml": decision,
    "deep-learning": lambda: crop(data.chelsea(), 0.0, 0.18, 0.95),
    "optimization": surface,
    "information-theory": bits,
    "essays": lambda: crop(data.moon(), 0.05, 0.0, 0.9),
}


def art(name: str) -> str:
    a = PICTURES[name]()
    a = resize(a, (H, W), order=0 if name == "information-theory" else 1, anti_aliasing=False)
    low, high = np.percentile(a, [1, 99])
    a = np.clip((a - low) / (high - low), 0, 1)
    bands = [120, 60, 40, 20, 1]  # block size of each vertical band
    width = W // len(bands)
    for i, n in enumerate(bands):
        band = a[:, i * width:(i + 1) * width]
        mean = band.reshape(H // n, n, width // n, n).mean(axis=(1, 3))
        a[:, i * width:(i + 1) * width] = np.kron(mean, np.ones((n, n)))
    base = np.array([int(COLOURS[name][k:k + 2], 16) for k in (1, 3, 5)], float)
    dark, light = base * 0.32, 255 - (255 - base) * 0.08
    rgb = np.where(a[..., None] < 0.5, dark + (base - dark) * 2 * a[..., None], base + (light - base) * (2 * a[..., None] - 1))
    buffer = io.BytesIO()
    Image.fromarray(rgb.round().astype(np.uint8)).save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def main() -> None:
    books = json.loads(subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module", "-e",
         "import { books } from './scripts/ebook/books.mjs'; console.log(JSON.stringify({ en: books('en'), 'zh-tw': books('zh-tw') }))"],
        cwd=ROOT, check=True, capture_output=True, text=True).stdout)
    fonts = (ROOT / "node_modules/@fontsource-variable").as_uri()
    OUT.mkdir(exist_ok=True)
    pictures = {name: art(name) for name in PICTURES}
    with sync_playwright() as p, tempfile.TemporaryDirectory() as folder:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"), args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1200, "height": 1800})
        for lang, items in books.items():
            for book in items:
                name = book["id"]
                if name == "essays":
                    kicker = "文章" if lang == "zh-tw" else "Essays"
                else:
                    kicker = f"課程 {book['number']}／8" if lang == "zh-tw" else f"Course {book['number']} of 8"
                size = 128 if lang == "zh-tw" or len(book["title"]) <= 20 else 104
                html = f"""<!DOCTYPE html><html lang="{'zh-Hant' if lang == 'zh-tw' else 'en'}"><meta charset="utf-8">
<link rel="stylesheet" href="{fonts}/bricolage-grotesque/index.css"><link rel="stylesheet" href="{fonts}/noto-sans-tc/index.css">
<style>*{{margin:0;box-sizing:border-box}}body{{width:1200px;height:1800px;background:{COLOURS[name]};color:#fff;font-family:'Bricolage Grotesque Variable','Noto Sans TC Variable',sans-serif}}
img{{display:block;width:1200px;height:1080px}}main{{height:720px;padding:64px 72px 60px;display:flex;flex-direction:column}}
p{{font-size:40px;font-weight:500}}h1{{font-size:{size}px;line-height:1.08;font-weight:700;letter-spacing:-0.01em;margin-top:28px;text-wrap:balance}}:lang(zh) h1{{line-height:1.2;letter-spacing:0}}.b{{margin-top:auto;font-size:46px;font-weight:600}}</style>
<img src="data:image/png;base64,{pictures[name]}"><main><p>{kicker}</p><h1>{book['title']}</h1><p class="b">Pixels → Perception</p></main></html>"""
                file = Path(folder) / "cover.html"
                file.write_text(html, encoding="utf-8")
                page.goto(file.as_uri())
                page.evaluate("document.fonts.ready")
                assert page.evaluate("document.querySelector('main').scrollHeight <= 720"), f"{lang} {name}: the title does not fit"
                Image.open(io.BytesIO(page.screenshot())).convert("RGB").save(OUT / f"{lang}-{name}.jpg", quality=82, optimize=True)
        browser.close()


if __name__ == "__main__":
    main()
