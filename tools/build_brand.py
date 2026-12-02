#!/usr/bin/env python3
"""Generate the PhosKinTime marks (SVG) in docs/assets/brand/. Needs only the standard library.

The mark shares the visual language of the sibling projects KinOpt, TFOpt and PhosKinTime-Vis (navy tile, drafting
grid, copper gear), with PhosKinTime's subject inside: a kinase drives a protein's phosphosites, and that protein, as a
transcription factor, regulates a target gene, so signalling and gene regulation are one coupled network, above a
fitted time course through observations. The wordmark's letters "PhosKinTime" are drawn here as monoline geometric
strokes (original shapes, no font outlines), so they render identically everywhere; the subtitle is SVG text in the
viewer's sans-serif font. No third-party glyph or font file is used or copied.

Usage:
    pixi run -e dev python tools/build_brand.py
Rasters (logo-512.png, apple-touch-icon.png, favicon.ico) are made from the SVGs with Inkscape when it is on PATH.
"""
import argparse
import math
import shutil
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets" / "brand"
NAVY, NAVY_LINE, COPPER, COPPER_DARK = "#1f2a44", "#34415f", "#c4692f", "#8f4a22"
ORANGE, AMBER, RED, TEAL, BLUE, EDGE = "#ff9f1c", "#ffbf69", "#e71d36", "#2ec4b6", "#3a8fd6", "#8fa3c7"
# Second line of the wordmark: a neutral description (PhosKinTime lives at bibymaths/phoskintime).
SUBTITLE = "Signalling and gene-regulation network dynamics"
SUBTITLE_FONT = "'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"


def gear(cx, cy, outer, root, inner, teeth):
    """A gear ring as one path (outer toothed contour plus a circular hole, even-odd)."""
    step = 2 * math.pi / teeth
    pts = []
    for i in range(teeth):
        a = i * step - math.pi / 2
        for da, r in ((-0.30, root), (-0.19, outer), (0.19, outer), (0.30, root)):
            pts.append((cx + r * math.cos(a + da * step), cy + r * math.sin(a + da * step)))
    d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"
    hole = f"M{cx - inner} {cy}a{inner} {inner} 0 1 0 {2 * inner} 0a{inner} {inner} 0 1 0 {-2 * inner} 0Z"
    return d + hole


def mark(prefix="m"):
    """The full mark on a 512 x 512 canvas (returns inner SVG)."""
    grid = "".join(f"M{v} 0V512M0 {v}H512" for v in (64, 256, 448))
    # A kinase (blue) drives the phosphosites (amber) of a protein (teal); that protein regulates a target gene (red):
    # the signalling layer and the gene-regulatory layer of one coupled network.
    kinase, protein, gene = (160, 140), (300, 168), (232, 246)  # gene: top centre of the gene box
    site_xy = ((348, 118), (366, 152))
    edges = (f'<path d="M{kinase[0]} {kinase[1]}L{protein[0]} {protein[1]}" stroke="{EDGE}" stroke-width="16" '
             f'stroke-linecap="round"/>'
             f'<path d="M{protein[0]} {protein[1]}L{gene[0]} {gene[1]}" stroke="{EDGE}" stroke-width="10" '
             f'stroke-linecap="round"/>')
    links = "".join(f'<path d="M{protein[0]} {protein[1]}L{sx} {sy}" stroke="{AMBER}" stroke-width="6" '
                    f'stroke-linecap="round"/>' for sx, sy in site_xy)
    nodes = (f'<circle cx="{kinase[0]}" cy="{kinase[1]}" r="30" fill="{BLUE}"/>'
             f'<circle cx="{protein[0]}" cy="{protein[1]}" r="30" fill="{TEAL}"/>')
    sites = "".join(f'<circle cx="{sx}" cy="{sy}" r="11" fill="{AMBER}"/>' for sx, sy in site_xy)
    obs = ((136, 352), (174, 340), (212, 316), (262, 322), (312, 338), (362, 326), (404, 306))
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="9"/>' for x, y in obs)
    return f"""<defs>
<linearGradient id="{prefix}-wave" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{ORANGE}"/><stop offset="0.55" stop-color="{AMBER}"/><stop offset="1" stop-color="{RED}"/></linearGradient>
<clipPath id="{prefix}-in"><circle cx="256" cy="256" r="164"/></clipPath>
<clipPath id="{prefix}-tile"><rect width="512" height="512" rx="104"/></clipPath>
</defs>
<g clip-path="url(#{prefix}-tile)"><rect width="512" height="512" fill="{NAVY}"/><path d="{grid}M0 0L512 512M512 0L0 512" stroke="{NAVY_LINE}" stroke-width="3" fill="none"/></g>
<path d="{gear(256, 256, 232, 200, 172, 12)}" fill="{COPPER}" fill-rule="evenodd" stroke="{COPPER_DARK}" stroke-width="6" stroke-linejoin="round"/>
<circle cx="256" cy="256" r="172" fill="{NAVY}"/>
<g clip-path="url(#{prefix}-in)">
<g fill="{BLUE}"><rect x="150" y="380" width="34" height="50" rx="5" opacity="0.35"/><rect x="194" y="364" width="34" height="66" rx="5" opacity="0.45"/><rect x="238" y="350" width="34" height="80" rx="5" opacity="0.6"/><rect x="282" y="362" width="34" height="68" rx="5" opacity="0.45"/><rect x="326" y="374" width="34" height="56" rx="5" opacity="0.35"/></g>
<path d="M92 368C140 368 170 326 214 316C256 306 280 338 322 334C364 330 388 308 424 302" stroke="url(#{prefix}-wave)" stroke-width="22" fill="none" stroke-linecap="round"/>
<g fill="#ffffff" stroke="{NAVY}" stroke-width="4">{dots}</g>
<path d="M104 266H408" stroke="{EDGE}" stroke-width="8" stroke-linecap="round"/>
{edges}{links}
</g>
<g stroke="#ffffff" stroke-width="6">{nodes}{sites}</g>
<rect x="{gene[0] - 50}" y="{gene[1]}" width="100" height="40" rx="10" fill="{RED}" stroke="#ffffff" stroke-width="6"/>
<path d="M{gene[0] + 30} {gene[1] - 4}V{gene[1] - 26}H{gene[0] + 58}" fill="none" stroke="#ffffff" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M{gene[0] + 56} {gene[1] - 38}L{gene[0] + 74} {gene[1] - 26}L{gene[0] + 56} {gene[1] - 14}Z" fill="#ffffff"/>"""


def favicon():
    """Simplified mark that stays legible at 16 px: tile, copper ring, weighted edges, target gene."""
    return f"""<rect width="64" height="64" rx="14" fill="{NAVY}"/>
<path d="{gear(32, 32, 30, 25.5, 21.5, 8)}" fill="{COPPER}" fill-rule="evenodd"/>
<path d="M19 20L38 24M38 24L30 36" stroke="{EDGE}" stroke-width="5" stroke-linecap="round"/>
<circle cx="19" cy="20" r="5" fill="{BLUE}"/><circle cx="38" cy="24" r="5" fill="{TEAL}"/>
<rect x="19" y="34" width="22" height="11" rx="3" fill="{RED}" stroke="#fff" stroke-width="2"/>"""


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
    if not args.no_rasters:
        rasters()
    print("wrote", ", ".join(sorted(p.name for p in OUT.iterdir())))


if __name__ == "__main__":
    main()
