"""Render a claim as a scanned paper form.

The layout follows the CMS-1500 (the standard US professional claim form) in
spirit: numbered boxes, a service-line grid, and a mailroom "RECEIVED" stamp.
It is simplified and clearly marked as synthetic.

Difficulty only changes how hard the document is to read, never the content:
  easy    typed values, straight scan
  medium  slight skew, scanner noise, mild blur
  hard    hand-filled look (oblique, jittered characters), more skew and noise,
          heavy JPEG compression, and a faded stamp
"""

import random
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).parent / "assets" / "fonts"
W, H = 1240, 1600
INK = (25, 30, 60)


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), size)


def fmt_date(iso: str) -> str:
    return date.fromisoformat(iso).strftime("%m/%d/%Y") if iso else ""


def fmt_money(x: float) -> str:
    return f"{x:,.2f}"


def _value(draw: ImageDraw.ImageDraw, xy, text: str, hand: bool, rng: random.Random, size: int = 24) -> None:
    if not hand:
        draw.text(xy, text, font=_font("DejaVuSansMono.ttf", size), fill=INK)
        return
    # "Hand-filled": oblique font, each character nudged a little.
    f = _font("DejaVuSans-Oblique.ttf", size + 2)
    x, y = xy
    for ch in text:
        draw.text((x + rng.uniform(-1, 1), y + rng.uniform(-2, 2)), ch, font=f, fill=INK)
        x += f.getlength(ch) + rng.uniform(-0.5, 1.2)


def _box(draw, x, y, w, h, label: str) -> None:
    draw.rectangle([x, y, x + w, y + h], outline=(170, 40, 40), width=1)
    draw.text((x + 6, y + 4), label, font=_font("DejaVuSans.ttf", 13), fill=(170, 40, 40))


def _stamp(received_iso: str, faded: bool, rng: random.Random) -> Image.Image:
    img = Image.new("RGBA", (330, 120), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    alpha = 120 if faded else 210
    red = (190, 20, 30, alpha)
    d.rounded_rectangle([4, 4, 326, 116], radius=10, outline=red, width=4)
    d.text((28, 14), "RECEIVED", font=_font("DejaVuSans-Bold.ttf", 34), fill=red)
    d.text((28, 62), date.fromisoformat(received_iso).strftime("%b %d %Y").upper(),
           font=_font("DejaVuSans-Bold.ttf", 34), fill=red)
    return img.rotate(rng.uniform(-12, 12), expand=True, resample=Image.BICUBIC)


def draw_form(f: dict, hand: bool, faded_stamp: bool, rng: random.Random) -> Image.Image:
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((60, 40), "HEALTH INSURANCE CLAIM FORM", font=_font("DejaVuSans-Bold.ttf", 34), fill=(170, 40, 40))
    d.text((60, 86), "Harbor Health Plan  ·  synthetic test document, not a real claim",
           font=_font("DejaVuSans.ttf", 16), fill=(170, 40, 40))

    _box(d, 60, 130, 560, 80, "1a. INSURED'S ID NUMBER")
    _value(d, (75, 162), f["member_id"], hand, rng)
    _box(d, 620, 130, 560, 80, "23. PRIOR AUTHORIZATION NUMBER")
    _value(d, (635, 162), f["prior_auth"], hand, rng)
    _box(d, 60, 210, 760, 80, "2. PATIENT'S NAME (Last, First)")
    _value(d, (75, 242), f["patient_name"].upper(), hand, rng)
    _box(d, 820, 210, 360, 80, "3. PATIENT'S BIRTH DATE")
    _value(d, (835, 242), fmt_date(f["patient_dob"]), hand, rng)

    # Service lines (box 24)
    top = 340
    d.text((60, top - 30), "24. SERVICE LINES", font=_font("DejaVuSans-Bold.ttf", 15), fill=(170, 40, 40))
    cols = [(60, 220, "A. DATE OF SERVICE"), (280, 200, "D. CPT/HCPCS"), (480, 220, "E. DIAGNOSIS"),
            (700, 250, "F. CHARGES ($)"), (950, 230, "G. UNITS")]
    for x, w, label in cols:
        _box(d, x, top, w, 50, label)
    for i in range(6):  # the form always has six line rows, filled or not
        y = top + 50 + i * 62
        for x, w, _ in cols:
            d.rectangle([x, y, x + w, y + 62], outline=(200, 120, 120), width=1)
    for i, ln in enumerate(f["lines"]):
        y = top + 50 + i * 62
        _value(d, (75, y + 18), fmt_date(f["date_of_service"]), hand, rng)
        _value(d, (295, y + 18), ln["cpt"], hand, rng)
        _value(d, (495, y + 18), ln["icd"], hand, rng)
        _value(d, (715, y + 18), fmt_money(ln["charge"]), hand, rng)
        _value(d, (965, y + 18), str(ln["units"]), hand, rng)

    y0 = top + 50 + 6 * 62 + 40
    _box(d, 60, y0, 420, 80, "25. FEDERAL TAX I.D. NUMBER")
    _value(d, (75, y0 + 32), f["tax_id"], hand, rng)
    _box(d, 480, y0, 340, 80, "28. TOTAL CHARGE ($)")
    _value(d, (495, y0 + 32), fmt_money(f["total_charge"]), hand, rng)
    _box(d, 60, y0 + 80, 760, 130, "33. BILLING PROVIDER INFO")
    _value(d, (75, y0 + 115), f["provider_name"].upper(), hand, rng)
    d.text((75, y0 + 165), "33a. NPI", font=_font("DejaVuSans.ttf", 13), fill=(170, 40, 40))
    _value(d, (160, y0 + 158), f["provider_npi"], hand, rng)

    stamp = _stamp(f["date_received"], faded_stamp, rng)
    img.paste(stamp, (rng.randint(840, 880), rng.randint(y0 + 10, y0 + 90)), stamp)
    d.text((60, H - 60), "Synthetic data generated by ClaimBench. All people, providers, and identifiers are fictional.",
           font=_font("DejaVuSans.ttf", 14), fill=(150, 150, 150))
    return img


def scan(img: Image.Image, difficulty: str, rng: random.Random) -> np.ndarray:
    a = np.array(img)[:, :, ::-1].copy()  # PIL RGB -> OpenCV BGR
    if difficulty == "easy":
        return a
    angle = rng.uniform(-1.5, 1.5) if difficulty == "medium" else rng.uniform(-3.5, 3.5)
    m = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
    a = cv2.warpAffine(a, m, (W, H), borderValue=(245, 245, 240))
    noise_sd = 8 if difficulty == "medium" else 16
    noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, noise_sd, a.shape[:2])
    a = np.clip(a.astype(np.int16) + noise[..., None].astype(np.int16), 0, 255).astype(np.uint8)
    a = cv2.GaussianBlur(a, (3, 3), 0.8 if difficulty == "medium" else 1.2)
    if difficulty == "hard":  # uneven lighting from a phone scan
        grad = np.linspace(1.0, rng.uniform(0.78, 0.9), W, dtype=np.float32)
        a = np.clip(a * grad[None, :, None], 0, 255).astype(np.uint8)
    return a


def render_claim(fields: dict, difficulty: str, seed: int, out: Path) -> Path:
    rng = random.Random(seed)
    img = draw_form(fields, hand=difficulty == "hard", faded_stamp=difficulty == "hard", rng=rng)
    a = scan(img, difficulty, rng)
    quality = {"easy": 90, "medium": 70, "hard": 40}[difficulty]
    cv2.imwrite(str(out), a, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return out
