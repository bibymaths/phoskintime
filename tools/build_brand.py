#!/usr/bin/env python3
"""Generate the PhosKinTime marks (SVG) in docs/assets/brand/. Needs only the standard library.

The mark draws the model the way the SBML ecosystem describes it, in the manner of an SBGN process diagram, between two
angle brackets (the model as SBML): a kinase (blue) catalyses the phosphorylation of a protein (teal, process square
with the catalysis arc), the phosphoprotein (amber P), as a transcription factor, regulates a target gene (red), and
below, a fitted time course runs through observations. The colours are those shared with the sibling projects KinOpt,
TFOpt and PhosKinTime-Vis. The wordmark's letters "PhosKinTime" are drawn here as monoline geometric strokes (original
shapes, no font outlines), so they render identically everywhere; the subtitle is SVG text in the viewer's sans-serif
font. All shapes are original; no third-party logo, glyph or font file is used or copied.

Usage:
    pixi run -e dev python tools/build_brand.py
The app's favicon (phoskintime/networkmodel/app/static/favicon.svg) is written too. Rasters (logo-512.png, apple-touch-icon.png,
favicon.ico) are made from the SVGs with Inkscape when it is on PATH.
"""
import argparse
import shutil
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets" / "brand"
APP_FAVICON = ROOT / "phoskintime" / "networkmodel" / "app" / "static" / "favicon.svg"
NAVY, COPPER = "#1f2a44", "#c4692f"
ORANGE, AMBER, RED, TEAL, BLUE, EDGE = "#ff9f1c", "#ffbf69", "#e71d36", "#2ec4b6", "#3a8fd6", "#8fa3c7"
# Second line of the wordmark: a neutral description (PhosKinTime lives at bibymaths/phoskintime).
SUBTITLE = "Signalling and gene-regulation network dynamics"
SUBTITLE_FONT = "'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"


def brackets(x_left, x_right, top, bottom, depth, width):
    """The two copper angle brackets around the mark: the model written as SBML."""
    mid = (top + bottom) / 2
    d = (f"M{x_left + depth} {top}L{x_left} {mid:g}L{x_left + depth} {bottom}"
         f"M{x_right - depth} {top}L{x_right} {mid:g}L{x_right - depth} {bottom}")
    return (f'<path d="{d}" fill="none" stroke="{COPPER}" stroke-width="{width}" stroke-linecap="round" '
            f'stroke-linejoin="round"/>')


def arrowhead(x, y, size, direction):
    """A filled arrow head with its tip at (x, y), pointing "right" or "down"."""
    if direction == "right":
        pts = f"M{x} {y}L{x - size} {y - size * 0.62:g}L{x - size} {y + size * 0.62:g}Z"
    else:
        pts = f"M{x} {y}L{x - size * 0.62:g} {y - size}L{x + size * 0.62:g} {y - size}Z"
    return f'<path d="{pts}" fill="#ffffff"/>'


def mark(prefix="m"):
    """The full mark on a 512 x 512 canvas (returns inner SVG)."""
    line = 'fill="none" stroke="#ffffff" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"'
    # signalling: protein -> (process square, catalysed by the kinase) -> phosphoprotein
    reaction = (f'<path d="M200 206H240M272 206H292" {line}/>{arrowhead(310, 206, 24, "right")}'
                f'<rect x="240" y="190" width="32" height="32" rx="4" fill="{NAVY}" stroke="#ffffff" stroke-width="8"/>'
                f'<path d="M256 138V167" {line}/>'
                f'<circle cx="256" cy="178" r="10" fill="{NAVY}" stroke="#ffffff" stroke-width="7"/>')
    kinase = f'<circle cx="256" cy="100" r="40" fill="{BLUE}"/>'
    proteins = "".join(f'<rect x="{x}" y="178" width="102" height="56" rx="28" fill="{TEAL}"/>' for x in (98, 310))
    phosphate = (f'<circle cx="400" cy="172" r="29" fill="{AMBER}" stroke="{NAVY}" stroke-width="7"/>'
                 f'<path d="M392 188V156H403a9.5 9.5 0 0 1 0 19H392" fill="none" stroke="{NAVY}" stroke-width="8" '
                 f'stroke-linecap="round" stroke-linejoin="round"/>')
    # gene regulation: the phosphoprotein as a transcription factor of a target gene (box with transcription start)
    regulation = f'<path d="M361 236V258" {line}/>{arrowhead(361, 281, 24, "down")}'
    dna = (f'<path d="M154 308H424" stroke="{EDGE}" stroke-width="9" stroke-linecap="round"/>'
           f'<path d="M212 304V278H244" {line}/>{arrowhead(264, 278, 24, "right")}')
    gene = f'{dna}<rect x="308" y="286" width="106" height="44" rx="8" fill="{RED}"/>'
    # time: a fitted trajectory through observations
    course = (f'<path d="M104 342V430H414" fill="none" stroke="{EDGE}" stroke-width="7" stroke-linecap="round" '
              f'stroke-linejoin="round"/>'
              f'<path d="M104 420C130 420 140 350 176 348C214 346 224 394 266 396C312 398 340 372 414 368" '
              f'stroke="url(#{prefix}-wave)" stroke-width="16" fill="none" stroke-linecap="round"/>')
    obs = ((136, 384), (176, 346), (220, 376), (270, 399), (336, 382), (408, 367))
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="9" fill="#ffffff" stroke="{NAVY}" stroke-width="4"/>' for x, y in obs)
    return (f'<defs><linearGradient id="{prefix}-wave" gradientUnits="userSpaceOnUse" x1="104" y1="0" x2="414" y2="0">'
            f'<stop offset="0" stop-color="{ORANGE}"/><stop offset="0.55" stop-color="{AMBER}"/>'
            f'<stop offset="1" stop-color="{RED}"/></linearGradient></defs>'
            f'<rect width="512" height="512" rx="104" fill="{NAVY}"/>'
            f'{brackets(38, 474, 168, 344, 30, 18)}{course}{dots}{reaction}{regulation}{gene}{kinase}{proteins}{phosphate}')


def favicon():
    """Simplified mark that stays legible at 16 px: tile, brackets, kinase, phosphorylation, time course."""
    return (f'<rect width="64" height="64" rx="14" fill="{NAVY}"/>'
            f'{brackets(5, 59, 21, 43, 4, 3.5)}'
            f'<path d="M32 18V30M24 30H40" stroke="#ffffff" stroke-width="3" stroke-linecap="round" fill="none"/>'
            f'<circle cx="32" cy="15" r="7" fill="{BLUE}"/>'
            f'<circle cx="19" cy="30" r="7" fill="{TEAL}"/><circle cx="45" cy="30" r="7" fill="{TEAL}"/>'
            f'<circle cx="49" cy="23" r="5" fill="{AMBER}" stroke="{NAVY}" stroke-width="1.5"/>'
            f'<path d="M15 53C20 53 22 41 29 42C36 43 37 50 49 47" stroke="{ORANGE}" stroke-width="4.5" fill="none" '
            f'stroke-linecap="round"/>')


# Monoline glyphs on a cap height of 72 (baseline y = 112): (path at pen position x, advance width).
GLYPHS = {
    "P": (lambda x: f"M{x + 6} 112V40H{x + 32}a20 17 0 0 1 0 34H{x + 6}", 60),
    "h": (lambda x: f"M{x + 6} 36V112M{x + 6} 80q0 -22 22 -22q22 0 22 22V112", 58),
    "o": (lambda x: f"M{x + 4} 85a24 27 0 1 0 48 0a24 27 0 1 0 -48 0Z", 60),
    "s": (lambda x: f"M{x + 42} 64q-6 -6 -18 -6q-18 0 -18 13q0 12 18 14q20 2 20 14q0 13 -20 13q-14 0 -22 -8", 52),
    "K": (lambda x: f"M{x + 6} 40V112M{x + 50} 40L{x + 6} 84M{x + 22} 70L{x + 52} 112", 60),
    "i": (lambda x: f"M{x + 8} 58V112M{x + 8} 40v0.01", 24),
    "n": (lambda x: f"M{x + 6} 58V112M{x + 6} 80q0 -22 22 -22q22 0 22 22V112", 58),
    "T": (lambda x: f"M{x} 40H{x + 56}M{x + 28} 40V112", 64),
    "m": (lambda x: f"M{x + 6} 58V112M{x + 6} 78q0 -20 18 -20q18 0 18 20V112M{x + 42} 78q0 -20 18 -20q18 0 18 20V112",
          86),
    "e": (lambda x: f"M{x + 6} 86H{x + 50}q0 -28 -22 -28q-24 0 -24 27q0 27 26 27q14 0 20 -8", 58),
}


def letters(text, x, color, width=15):
    """``text`` as stroked monoline glyphs starting at ``x``; returns (svg, advance width)."""
    parts, pen = [], x
    for ch in text:
        draw, advance = GLYPHS[ch]
        parts.append(draw(pen))
        pen += advance
    path = "".join(parts)
    return (f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" '
            f'stroke-linejoin="round"/>'), pen - x


def svg(view_w, view_h, body, label):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {view_w} {view_h}" role="img" aria-label="{label}">{body}</svg>\n'


def wordmark(ink, accent, sub):
    a, wa = letters("PhosKin", 196, ink)
    b, wb = letters("Time", 196 + wa + 6, accent)
    c = (f'<text x="198" y="176" font-family="{SUBTITLE_FONT}" font-size="30" font-weight="600" '
         f'fill="{sub}">{SUBTITLE}</text>')
    width = round(max(196 + wa + 6 + wb, 198 + 0.56 * 30 * len(SUBTITLE)) + 12)
    icon = f'<g transform="translate(0 6) scale({168 / 512})">{mark("w")}</g>'
    return svg(width, 184, icon + a + b + c, f"PhosKinTime: {SUBTITLE}")


def svgs() -> dict:
    """Every SVG mark, by file name (what ``main`` writes)."""
    return {
        "logo.svg": svg(512, 512, mark(), "PhosKinTime"),
        "favicon.svg": svg(64, 64, favicon(), "PhosKinTime"),
        "wordmark-light.svg": wordmark(NAVY, "#12857b", "#a3531f"),
        "wordmark-dark.svg": wordmark("#f4f6fb", TEAL, "#e8935c"),
    }


def rasters():
    """PNG and ICO versions, if Inkscape is available."""
    inkscape = shutil.which("inkscape")
    if not inkscape:
        print("inkscape not found: rasters not written")
        return
    for name, src, size in (("logo-512.png", "logo.svg", 512), ("apple-touch-icon.png", "logo.svg", 180),
                            ("favicon-16.png", "favicon.svg", 16), ("favicon-32.png", "favicon.svg", 32),
                            ("favicon-48.png", "favicon.svg", 48)):
        subprocess.run([inkscape, str(OUT / src), "-w", str(size), "-h", str(size), "-o", str(OUT / name)],
                       check=True, capture_output=True)
    # ICO container with PNG entries (16, 32, 48)
    images = [(s, (OUT / f"favicon-{s}.png").read_bytes()) for s in (16, 32, 48)]
    head = bytearray(6 + 16 * len(images))
    struct.pack_into("<HHH", head, 0, 0, 1, len(images))
    offset = len(head)
    for i, (s, data) in enumerate(images):
        struct.pack_into("<BBBBHHII", head, 6 + 16 * i, s, s, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    (OUT / "favicon.ico").write_bytes(bytes(head) + b"".join(d for _, d in images))
    for s in (16, 32, 48):
        (OUT / f"favicon-{s}.png").unlink()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-rasters", action="store_true", help="write only the SVGs")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in svgs().items():
        (OUT / name).write_text(text)
    APP_FAVICON.write_text(svgs()["favicon.svg"])
    if not args.no_rasters:
        rasters()
    print("wrote", ", ".join(sorted(p.name for p in OUT.iterdir())))


if __name__ == "__main__":
    main()
