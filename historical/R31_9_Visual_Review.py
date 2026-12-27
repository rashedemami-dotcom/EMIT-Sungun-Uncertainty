from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont
import pandas as pd
import zipfile
import hashlib
import json
import math

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
BASE = ROOT / "12_Major_Revision/R31_Final_Figures"

OUT = ROOT / "12_Major_Revision/R31_Visual_Review"
PREVIEW = OUT / "Previews"
SHEETS = OUT / "Contact_Sheets"

for p in [OUT, PREVIEW, SHEETS]:
    p.mkdir(parents=True, exist_ok=True)

assert BASE.is_dir()

try:
    font = ImageFont.truetype("arial.ttf", 23)
    small = ImageFont.truetype("arial.ttf", 18)
    bold = ImageFont.truetype("arialbd.ttf", 32)
except OSError:
    font = ImageFont.load_default()
    small = font
    bold = font

files = sorted(BASE.rglob("*.png"))

assert files, "No PNG figures found"

inventory = []
preview_files = []
sheet_files = []

for i, p in enumerate(files, 1):

    rel = p.relative_to(BASE)
    stage = rel.parts[0]

    with Image.open(p) as original:

        original.load()

        width, height = original.size
        dpi = original.info.get("dpi")

        im = original.convert("RGBA")

        background = Image.new(
            "RGBA", im.size, "white"
        )

        background.alpha_composite(im)

        im = background.convert("RGB")

        im.thumbnail(
            (2400, 1800),
            Image.Resampling.LANCZOS
        )

        name = f"F{i:03d}_{stage}_{p.stem}.jpg"

        dst = PREVIEW / name

        im.save(
            dst,
            quality=92,
            subsampling=0
        )

    pdf = p.with_suffix(".pdf")
    svg = p.with_suffix(".svg")

    inventory.append({
        "figure_id": f"F{i:03d}",
        "stage": stage,
        "figure_name": p.stem,
        "relative_path": str(rel),
        "width_px": width,
        "height_px": height,
        "dpi": str(dpi),
        "png_bytes": p.stat().st_size,
        "pdf_exists": pdf.is_file(),
        "svg_exists": svg.is_file(),
        "preview": name
    })

    preview_files.append(dst)

    print(
        f"F{i:03d}",
        stage,
        p.stem,
        f"{width}x{height}"
    )

df = pd.DataFrame(inventory)

df.to_csv(
    OUT / "01_Figure_Inventory.csv",
    index=False,
    encoding="utf-8-sig"
)

# Contact sheets grouped by scientific stage

CELL_W = 1000
CELL_H = 790
HEADER = 85
COLS = 2
PER_PAGE = 6

for stage, block in df.groupby(
    "stage", sort=True
):

    records = block.to_dict("records")

    pages = math.ceil(
        len(records) / PER_PAGE
    )

    for page in range(pages):

        batch = records[
            page*PER_PAGE:(page+1)*PER_PAGE
        ]

        rows = math.ceil(
            len(batch) / COLS
        )

        sheet = Image.new(
            "RGB",
            (
                CELL_W*COLS,
                HEADER + CELL_H*rows
            ),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        draw.text(
            (30, 22),
            f"{stage} | Page {page+1}/{pages}",
            fill="#172b3a",
            font=bold
        )

        for j, record in enumerate(batch):

            x = (j % COLS)*CELL_W
            y = HEADER + (j // COLS)*CELL_H

            draw.rectangle(
                (
                    x+10, y+10,
                    x+CELL_W-10,
                    y+CELL_H-10
                ),
                outline="#cbd5e1",
                width=2
            )

            draw.text(
                (x+25, y+22),
                record["figure_id"],
                fill="#172b3a",
                font=font
            )

            label = record[
                "figure_name"
            ].replace("_", " ")

            # Wrap long figure names

            words = label.split()
            lines = []
            line = ""

            for word in words:

                test = (
                    line + " " + word
                ).strip()

                if draw.textlength(
                    test, font=small
                ) > CELL_W-50:

                    if line:
                        lines.append(line)

                    line = word

                else:
                    line = test

            if line:
                lines.append(line)

            for k, text in enumerate(lines):

                draw.text(
                    (x+25, y+55+k*23),
                    text,
                    fill="#334155",
                    font=small
                )

            top = y+65+len(lines)*23

            available_h = (
                y+CELL_H-35-top
            )

            with Image.open(
                PREVIEW / record["preview"]
            ) as im:

                im = ImageOps.contain(
                    im,
                    (
                        CELL_W-50,
                        available_h
                    ),
                    Image.Resampling.LANCZOS
                )

                sheet.paste(
                    im,
                    (
                        x+(CELL_W-im.width)//2,
                        top+(available_h-im.height)//2
                    )
                )

        dst = SHEETS / (
            f"{stage}_Page_{page+1:02d}.jpg"
        )

        sheet.save(
            dst,
            quality=93,
            subsampling=0
        )

        sheet_files.append(dst)

        print("CONTACT SHEET:", dst.name)

# GeoTIFF inventory without copying raster data

rasters = sorted(BASE.rglob("*.tif"))

pd.DataFrame([
    {
        "relative_path": str(
            p.relative_to(BASE)
        ),
        "size_bytes": p.stat().st_size
    }
    for p in rasters
]).to_csv(
    OUT / "02_GeoTIFF_Inventory.csv",
    index=False
)

report = {
    "status": "READY_FOR_VISUAL_REVIEW",
    "png_figures": len(files),
    "three_format_figures": int(
        (
            df["pdf_exists"]
            & df["svg_exists"]
        ).sum()
    ),
    "contact_sheets": len(sheet_files),
    "individual_previews": len(preview_files),
    "geotiffs": len(rasters),
    "original_files_modified": False,
    "model_rerun": False,
    "optimization_rerun": False,
    "visual_review_completed": False
}

report_path = OUT / "03_Review_Report.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

# Package only files needed for visual review

zip_path = ROOT / "R31_Visual_Review.zip"

package = (
    preview_files
    + sheet_files
    + [
        OUT / "01_Figure_Inventory.csv",
        OUT / "02_GeoTIFF_Inventory.csv",
        report_path
    ]
)

with zipfile.ZipFile(
    zip_path,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=5
) as z:

    for p in package:

        z.write(
            p,
            p.relative_to(OUT)
        )

with zipfile.ZipFile(zip_path) as z:

    assert z.testzip() is None

    assert len(z.namelist()) == len(package)

hasher = hashlib.sha256()

with zip_path.open("rb") as f:

    for chunk in iter(
        lambda: f.read(1024*1024), b""
    ):
        hasher.update(chunk)

print("\n" + "="*65)
print(json.dumps(report, indent=2))
print("="*65)

print("ZIP:", zip_path)
print(
    "ZIP SIZE MB:",
    round(zip_path.stat().st_size/1e6, 2)
)
print("SHA256:", hasher.hexdigest())
print("ZIP INTEGRITY: PASS")
print("R31.9A COMPLETED")
print("READY FOR VISUAL REVIEW")
