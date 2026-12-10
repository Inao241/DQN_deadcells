"""Draw a navigation graph over the collision grid (debugging): solid grey, one-way blue, ladders
green, doors orange, nodes light, reachable nodes green, a path red, start / goals marked."""
import numpy as np
from PIL import Image, ImageDraw


def render(G, path=None, reach=None, start=None, goals=(), crop=None, scale=4, out=None):
    L = G.layers
    hei, wid = L["solid"].shape
    img = np.full((hei, wid, 3), 20, np.uint8)
    img[L["solid"]] = (110, 110, 110)
    img[L["oneway"]] = (70, 110, 220)
    img[L["ladder"]] = (60, 170, 60)
    for (cx, cy) in G.doors:
        img[cy, cx] = (240, 150, 30)
    for (cx, cy) in G.nodes:
        img[cy, cx] = (150, 60, 60)
    for (cx, cy) in reach or ():
        img[cy, cx] = (40, 200, 90)
    for (cx, cy) in G.spikes:
        if 0 <= cy < hei and 0 <= cx < wid:
            img[cy, cx] = (230, 40, 200)
    if crop:
        x0, y0, x1, y1 = crop
        img = img[y0:y1, x0:x1]
    else:
        x0 = y0 = 0
    im = Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)

    def c(n):
        return ((n[0] - x0 + 0.5) * scale, (n[1] - y0 + 0.5) * scale)

    if path:
        pts = [c(start)] + [c(n) for n, _ in path] if start else [c(n) for n, _ in path]
        d.line(pts, fill=(255, 50, 50), width=2)
    if start:
        x, y = c(start)
        d.ellipse((x - 4, y - 4, x + 4, y + 4), outline=(255, 255, 0), width=2)
    for gnode in goals:
        x, y = c(gnode)
        d.rectangle((x - 4, y - 4, x + 4, y + 4), outline=(255, 0, 255), width=2)
    if out:
        im.save(out)
    return im
