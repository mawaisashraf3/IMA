"""Render the observed-image comparison without redistributing road imagery."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = {"TuSimple (16)": "spatial-pilot", "TuSimple (88)": "tusimple-expanded",
             "BDD100K (56)": "bdd-pilot", "CULane (46)": "culane-pilot"}
    data = {}
    for label, run in cases.items():
        path = args.runs / run / "summary.json"
        if path.exists():
            values = json.loads(path.read_bytes())
            data[label] = [row for row in values if row["split"] == "test" and row["condition"] == "observed"]
    if not data:
        raise ValueError("No completed held-out run summaries")

    pic = Image.new("RGB", (1800, 760), "white")
    draw = ImageDraw.Draw(pic)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 24)
        large = ImageFont.truetype("DejaVuSans.ttf", 28)
    except OSError:
        font = ImageFont.load_default(size=24)
        large = ImageFont.load_default(size=28)
    colors = {"spatial": "#186990", "moments": "#bd572b"}
    for j, (title, metric, limit) in enumerate((("Instance F1", "f1", 0.16),
                                                ("Ordered-slot MAE (image width)", "ordered_slot_mae", 0.28))):
        left, top, right, bottom = 100 + 895 * j, 100, 820 + 895 * j, 604
        draw.text((left, 50), title, fill="#132437", font=large)
        for tick in range(5):
            value = limit * tick / 4
            y = bottom - (bottom - top) * tick / 4
            draw.line((left, y, right, y), fill="#d5dde4", width=2)
            draw.text((left - 14, y), f"{value:.2f}", fill="#263845", font=font, anchor="rm")
        for i, (label, records) in enumerate(data.items()):
            center = left + (i + 0.5) * (right - left) / len(data)
            draw.text((center, bottom + 24), label, fill="#263845", font=font, anchor="mt")
            for offset, (head, color) in zip((-32, 32), colors.items(), strict=True):
                sample = [r["metrics"][metric] if metric == "f1" else r[metric]
                          for r in records if r["decoder"] == head]
                if not sample:
                    continue
                x = center + offset
                summary = mean(sample)
                y = bottom - (bottom - top) * summary / limit
                draw.rectangle((x - 23, min(y, bottom - 2), x + 23, bottom), fill=color)
                if len(sample) > 1:
                    sd = stdev(sample)
                    cap_top = bottom - (bottom - top) * min(limit, summary + sd) / limit
                    cap_bottom = bottom - (bottom - top) * max(0, summary - sd) / limit
                    draw.line((x, cap_top, x, cap_bottom), fill="#131b22", width=3)
                    for cap in (cap_top, cap_bottom):
                        draw.line((x - 9, cap, x + 9, cap), fill="#131b22", width=3)
                draw.text((x, y - 7), f"{summary:.3f}", fill=color, font=font, anchor="mb")
    for offset, (head, color) in zip((555, 815), colors.items(), strict=True):
        draw.rectangle((offset, 703, offset + 23, 726), fill=color)
        draw.text((offset + 32, 713), head.capitalize(), fill="#263845", font=font, anchor="lm")
    draw.text((1110, 713), "Bars show seed SD where available", fill="#263845", font=font, anchor="lm")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pic.save(args.output, dpi=(300, 300))


if __name__ == "__main__":
    main()
