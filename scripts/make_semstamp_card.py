"""Draw the SemStamp explainer card: docs/semstamp_card.svg (1600 x 900, 16:9 slide).

    python scripts/make_semstamp_card.py

The PNG copy (docs/semstamp_card.png) was rendered by opening the SVG in a browser at 1600 x 900.

Numbers on the card come from the presentation run (examples/demo/rainwater_harvesting.docx,
4 LSH bits, lambda 0.25, margin 0): 37 of 53 transitions valid, p = 9.1e-12; original 12/53,
wrong key 11/53. Edit the constants below to change them.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "semstamp_card.svg"
W, H = 1600, 900
PW = 350                      # panel width: 4 panels + 3 gaps of 40 inside 40 px margins
CX = PW // 2
FONT = "DejaVu Sans, Liberation Sans, Arial, Helvetica, sans-serif"
MONO = "DejaVu Sans Mono, Liberation Mono, Consolas, monospace"
INK, SOFT, LINE = "#1f2937", "#6b7280", "#d1d5db"
BLUE, GREEN, RED, AMBER, BG = "#2563eb", "#16a34a", "#dc2626", "#d97706", "#f8fafc"
REGION_FILL = ["#e0e7ff", "#fce7f3", "#dcfce7", "#fef3c7", "#e0f2fe", "#ede9fe", "#ffe4e6", "#ecfccb"]

VALID, TOTAL, CHANCE = 37, 53, 13
P_TEXT = "p = 9 × 10⁻¹²"


def text(x, y, s, size=18, weight="normal", fill=INK, anchor="start", family=FONT, italic=False):
    style = " font-style='italic'" if italic else ""
    return (f"<text x='{x}' y='{y}' font-family='{family}' font-size='{size}' font-weight='{weight}' "
            f"fill='{fill}' text-anchor='{anchor}'{style}>{escape(s)}</text>")


def lines(x, y, rows, size=17, gap=24, **kw):
    return "".join(text(x, y + i * gap, r, size=size, **kw) for i, r in enumerate(rows))


def box(x, y, w, h, fill="#ffffff", stroke=LINE, r=12, sw=1.5):
    return f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='{r}' fill='{fill}' stroke='{stroke}' stroke-width='{sw}'/>"


def arrow(x1, y1, x2, y2, color=SOFT, sw=3):
    return (f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{color}' stroke-width='{sw}' "
            f"marker-end='url(#head)'/>")


def chip(x, y, label, fill, color="#ffffff", w=None, size=16):
    w = w or (12 + 10 * len(label))
    return (box(x, y, w, 30, fill=fill, stroke=fill, r=15) +
            text(x + w / 2, y + 21, label, size=size, weight="bold", fill=color, anchor="middle"))


def step_header(x, n, title, subtitle):
    return (f"<circle cx='{x + 26}' cy='186' r='20' fill='{BLUE}'/>" +
            text(x + 26, 193, str(n), size=20, weight="bold", fill="#fff", anchor="middle") +
            text(x + 58, 182, title, size=21, weight="bold") + text(x + 58, 206, subtitle, size=15, fill=SOFT))


def panel1(x):
    s = [box(x, 150, PW, 560), step_header(x + 10, 1, "Read the meaning", "every sentence becomes numbers")]
    s.append(box(x + 24, 236, PW - 48, 64, fill="#eff6ff", stroke="#bfdbfe"))
    s.append(lines(x + 40, 262, ["“The keeper found a bottle", "washed up on the shore.”"], size=16, italic=True))
    s.append(arrow(x + CX, 304, x + CX, 340))
    s.append(box(x + CX - 110, 344, 220, 52, fill="#1e3a8a", stroke="#1e3a8a"))
    s.append(text(x + CX, 376, "Sentence encoder", size=18, weight="bold", fill="#fff", anchor="middle"))
    s.append(arrow(x + CX, 400, x + CX, 436))
    s.append(text(x + CX, 462, "[0.12, −0.48, 0.91, … ]", size=16, family=MONO, anchor="middle"))
    s.append(text(x + CX, 486, "768 numbers = its meaning", size=15, fill=SOFT, anchor="middle"))
    # small meaning space with points
    s.append(box(x + CX - 120, 506, 240, 150, fill=BG))
    pts = [(95, 560, LINE), (130, 600, LINE), (175, 540, BLUE), (215, 615, LINE), (250, 560, LINE), (140, 530, LINE),
           (265, 625, LINE), (200, 575, LINE)]
    s += [f"<circle cx='{x + px - 5}' cy='{py}' r='{9 if c == BLUE else 6}' fill='{c}'/>" for px, py, c in pts]
    s.append(text(x + 190, 545, "this sentence", size=14, fill=BLUE))
    s.append(text(x + CX, 685, "Similar meanings land close together", size=15, fill=SOFT, anchor="middle"))
    return "".join(s)


def panel2(x):
    s = [box(x, 150, PW, 560), step_header(x + 10, 2, "Cut it with the key", "secret planes → numbered regions")]
    cx, cy, R = x + CX, 420, 130
    s.append(f"<clipPath id='disk'><circle cx='{cx}' cy='{cy}' r='{R}'/></clipPath>")
    # eight wedge regions shown (the real setup has 16)
    import math

    for i in range(8):
        a0, a1 = math.radians(i * 45 - 90), math.radians((i + 1) * 45 - 90)
        p0 = (cx + R * math.cos(a0), cy + R * math.sin(a0))
        p1 = (cx + R * math.cos(a1), cy + R * math.sin(a1))
        s.append(f"<path d='M{cx},{cy} L{p0[0]:.1f},{p0[1]:.1f} A{R},{R} 0 0,1 {p1[0]:.1f},{p1[1]:.1f} Z' "
                 f"fill='{REGION_FILL[i]}' stroke='#94a3b8' stroke-width='1.5'/>")
        am = math.radians(i * 45 - 67.5)
        s.append(text(cx + 0.68 * R * math.cos(am), cy + 0.68 * R * math.sin(am) + 7, str([3, 9, 1, 12, 7, 14, 2, 11][i]),
                      size=20, weight="bold", fill="#334155", anchor="middle"))
    for ang in (0, 45, 90, 135):
        a = math.radians(ang)
        s.append(f"<line x1='{cx - R * math.cos(a):.1f}' y1='{cy - R * math.sin(a):.1f}' x2='{cx + R * math.cos(a):.1f}' "
                 f"y2='{cy + R * math.sin(a):.1f}' stroke='{INK}' stroke-width='2.5' stroke-dasharray='7 5'/>")
    s.append(f"<circle cx='{cx + 12}' cy='{cy - 48}' r='9' fill='{BLUE}' stroke='#fff' stroke-width='2'/>")
    # key icon
    kx, ky = x + PW - 70, 250
    s.append(f"<circle cx='{kx}' cy='{ky}' r='14' fill='none' stroke='{AMBER}' stroke-width='5'/>"
             f"<line x1='{kx + 13}' y1='{ky}' x2='{kx + 42}' y2='{ky}' stroke='{AMBER}' stroke-width='5'/>"
             f"<line x1='{kx + 32}' y1='{ky}' x2='{kx + 32}' y2='{ky + 12}' stroke='{AMBER}' stroke-width='5'/>")
    s.append(text(x + 24, 256, "Secret key", size=17, weight="bold", fill=AMBER))
    s.append(lines(x + CX, 590, ["The key decides where the planes go.", "4 planes split meaning space",
                                   "into 16 regions (8 drawn here).", "Without the key, regions are invisible."],
                   size=15, fill=SOFT, anchor="middle", gap=22))
    return "".join(s)


def panel3(x):
    s = [box(x, 150, PW, 560), step_header(x + 10, 3, "Write by the rule", "keep only sentences in valid regions")]
    s.append(text(x + 24, 260, "Previous sentence is in region 7.", size=16, weight="bold"))
    s.append(text(x + 24, 286, "The key allows next:", size=16))
    for i, r in enumerate((2, 9, 11, 14)):
        s.append(chip(x + 24 + i * 74, 300, str(r), GREEN, w=60, size=17))
    s.append(text(x + 24, 368, "The model proposes candidates:", size=16))
    rows = [("A", "The tide had carried it far…", 4, False), ("B", "He held it up to the light…", 12, False),
            ("C", "Inside lay a folded letter…", 9, True)]  # noqa: E501
    for i, (k, t, reg, ok) in enumerate(rows):
        y = 384 + i * 70
        color = GREEN if ok else RED
        s.append(box(x + 24, y, PW - 48, 58, fill="#f0fdf4" if ok else "#fef2f2", stroke=color, sw=2 if ok else 1.2))
        s.append(text(x + 40, y + 24, f"{k}. {t}", size=15, italic=True))
        s.append(text(x + 40, y + 46, f"region {reg}", size=14, fill=SOFT))
        s.append(text(x + PW - 38, y + 47, "✓ keep" if ok else "✗ reject", size=16, weight="bold", fill=color,
                      anchor="end"))
    s.append(lines(x + CX, 622, ["About 1 candidate in 4 fits.", "Repeat for every sentence.",
                                   "The text still reads naturally."], size=15, fill=SOFT, anchor="middle", gap=22))
    return "".join(s)


def panel4(x):
    s = [box(x, 150, PW, 560), step_header(x + 10, 4, "Check by counting", "valid steps vs. chance")]
    s.append(text(x + 24, 262, "Each step between two sentences:", size=15))
    pattern = "GGRGGGRGGGGRGGGGRG"
    for i, c in enumerate(pattern):
        cxp, cyp = x + 34 + (i % 9) * 36, 292 + (i // 9) * 40
        fill = GREEN if c == "G" else RED
        if i % 9 < 8:
            s.append(f"<line x1='{cxp + 10}' y1='{cyp}' x2='{cxp + 26}' y2='{cyp}' stroke='{LINE}' stroke-width='3'/>")
        s.append(f"<circle cx='{cxp}' cy='{cyp}' r='11' fill='{fill}'/>")
    s.append(text(x + 24, 382, "green = valid for the key, red = not", size=14, fill=SOFT))
    # bars
    bx, bw = x + 24, PW - 48

    def bar(y, label, n, color, note):
        frac = n / TOTAL
        return (text(bx, y, label, size=15, weight="bold") + box(bx, y + 8, bw, 28, fill="#f1f5f9", stroke="#f1f5f9", r=6) +
                box(bx, y + 8, bw * frac, 28, fill=color, stroke=color, r=6) +
                text(bx + bw * frac + 8 if frac < 0.75 else bx + bw * frac - 8, y + 28, note, size=15, weight="bold",
                     fill=INK if frac < 0.75 else "#fff", anchor="start" if frac < 0.75 else "end"))

    s.append(bar(420, "Watermarked document", VALID, GREEN, f"{VALID} / {TOTAL}"))
    s.append(bar(488, "Expected by chance (25 %)", CHANCE, "#94a3b8", f"≈ {CHANCE} / {TOTAL}"))
    s.append(box(x + 24, 556, PW - 48, 100, fill="#f0fdf4", stroke=GREEN, sw=2.5))
    s.append(text(x + CX, 590, "Watermark detected", size=22, weight="bold", fill=GREEN, anchor="middle"))
    s.append(text(x + CX, 618, P_TEXT, size=17, weight="bold", anchor="middle"))
    s.append(text(x + CX, 642, "≈ 1 in 100 billion by chance", size=15, fill=SOFT, anchor="middle"))
    s.append(text(x + CX, 688, "Needs only the key and the encoder", size=15, fill=SOFT, anchor="middle"))
    return "".join(s)


def footer():
    items = [("Wrong key", "same text looks random: 11 / 53", RED),
             ("Original document", "not detected: 12 / 53", RED),
             ("Survives", "PDF export, small edits, OCR noise", GREEN),
             ("Limits", "needs 15+ sentences · not a full LLM paraphrase", AMBER)]
    s, x = [], 40
    widths = [330, 330, 360, 440]
    for (head, body, color), w in zip(items, widths):
        s.append(box(x, 742, w, 92, fill="#ffffff", stroke=color, sw=2))
        s.append(f"<rect x='{x}' y='742' width='8' height='92' rx='4' fill='{color}'/>")
        s.append(text(x + 24, 778, head, size=18, weight="bold", fill=color))
        s.append(text(x + 24, 806, body, size=15))
        x += w + 20
    return "".join(s)


def build() -> str:
    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}'>",
             "<defs><marker id='head' markerWidth='10' markerHeight='10' refX='8' refY='5' orient='auto'>"
             f"<path d='M0,0 L10,5 L0,10 Z' fill='{SOFT}'/></marker></defs>",
             f"<rect width='{W}' height='{H}' fill='{BG}'/>",
             text(40, 70, "How SemStamp hides a watermark in meaning", size=38, weight="bold"),
             text(40, 106, "A secret key decides which kinds of sentences may follow each other. The model writes only "
                           "sentences that follow this rule,", size=18, fill=SOFT),
             text(40, 130, "and a checker with the key counts how often the rule holds. An optional token mark (green-list bias, "
                           "delta 2.0) is added while writing.", size=18, fill=SOFT),
             
             panel1(40), panel2(430), panel3(820), panel4(1210)]
    for x in (390, 780, 1170):
        parts.append(arrow(x + 4, 430, x + 32, 430, color=BLUE, sw=4))
    parts += [footer(), text(W - 40, 878, "Sentence-mark numbers from the demo run: 54 sentences, 4 LSH bits, λ = 0.25. Token and sentence p-values are combined as 2 × the smaller",
                             size=13, fill=SOFT, anchor="end"), "</svg>"]
    return "".join(parts)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build(), encoding="utf-8")
    print(OUT)
