"""Draw the app icon: packaging/app.ico (Windows) and assets/icon.png (window icon).

    python tools/make_icon.py
"""
from __future__ import annotations

import math
import os

from PIL import Image, ImageDraw

ROOT = os.path.join(os.path.dirname(__file__), "..")
BG, ACCENT, LIGHT = (27, 29, 34, 255), (255, 122, 26, 255), (255, 176, 110, 255)


def draw(size: int = 1024) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=int(0.2 * size), fill=BG)
    # a sphere cut into plates: bars as wide as the circle is at their height
    n, r, cx, cy = 5, 0.34 * size, 0.5 * size, 0.5 * size
    pitch = 2 * r / n
    bar = 0.62 * pitch
    for i in range(n):
        y = cy - r + (i + 0.5) * pitch
        half = math.sqrt(max(r * r - (y - cy) ** 2, 0.0)) + 0.04 * size
        d.rounded_rectangle([cx - half, y - bar / 2, cx + half, y + bar / 2], radius=bar / 2,
                            fill=LIGHT if i == 1 else ACCENT)
    return img


def main() -> None:
    big = draw()
    png = os.path.join(ROOT, "src", "phoenix_stl", "assets", "icon.png")
    big.resize((256, 256), Image.LANCZOS).save(png)
    ico = os.path.join(ROOT, "packaging", "app.ico")
    big.save(ico, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    print("wrote", os.path.relpath(png, ROOT), "and", os.path.relpath(ico, ROOT))


if __name__ == "__main__":
    main()
