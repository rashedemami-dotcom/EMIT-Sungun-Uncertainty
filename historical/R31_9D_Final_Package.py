from pathlib import Path
from PIL import Image
import zipfile
import json
import hashlib
import pandas as pd

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
REV = ROOT / "12_Major_Revision"

PUB = REV / "R31_Publication_Final"
BASE = REV / "R31_Final_Figures"

OUT = ROOT / "13_Final_Article"
OUT.mkdir(parents=True, exist_ok=True)

PREVIEW = OUT / "Final_Publication_Previews"
PREVIEW.mkdir(parents=True, exist_ok=True)

# Validate completed reports

r1 = json.loads(
    (PUB / "P01_P03_Report.json")
    .read_text(encoding="utf-8-sig")
)

r2 = json.loads(
    (PUB / "P04_P07_Report.json")
    .read_text(encoding="utf-8-sig")
)

assert r1["status"] == "PASS"
assert r2["status"] == "PASS"

figures = sorted(PUB.glob("*.png"))

assert len(figures) == 21

inventory = []
package = {}

for p in figures:

    for ext in ["png", "pdf", "svg"]:

        f = p.with_suffix("." + ext)

        assert f.is_file(), f
        assert f.stat().st_size > 0

    with Image.open(p) as im:

        im.load()

        width, height = im.size
        dpi = im.info.get("dpi")

        im = im.convert("RGB")

        im.thumbnail(
            (2600, 2000),
            Image.Resampling.LANCZOS
        )

        dst = PREVIEW / (p.stem + ".jpg")

        im.save(
            dst,
            quality=94,
            subsampling=0
        )

    package[
        "01_Revised_Figures/" + dst.name
    ] = dst

    inventory.append({
        "figure": p.stem,
        "width": width,
        "height": height,
        "dpi": str(dpi),
        "formats": "PNG/PDF/SVG"
    })

    print("VERIFIED:", p.stem)

# Recover all scientific reports and compact tables

folders = [
    PUB,
    BASE,
    REV / "R30_Statistical_Analysis",
    REV / "R28B_Full_Scene",
    REV / "R26_R28_Full_Scene",
    REV / "R29_Nonlinear_Sensitivity/Full"
]

excluded_large_tables = []

for folder in folders:

    assert folder.is_dir(), folder

    for p in sorted(folder.rglob("*")):

        if not p.is_file():
            continue

        if p.suffix.lower() not in [
            ".csv", ".json"
        ]:
            continue

        if "Observation_Results" in p.parts:
            continue

        if "Observation_Cache" in p.parts:
            continue

        if p.stat().st_size > 5*1024*1024:

            excluded_large_tables.append(
                str(p.relative_to(ROOT))
            )

            continue

        name = (
            "02_Scientific_Results/"
            + p.relative_to(REV).as_posix()
        )

        package[name] = p

# Recover study-area and spectral-library figures

for p in sorted(
    (ROOT / "08_Figures").glob("*.png")
):

    package[
        "03_Previous_Figures/" + p.name
    ] = p

# Recover previous compact validation tables

for folder_name in [
    "02_Spectral_Library",
    "06_Validation"
]:

    folder = ROOT / folder_name

    if not folder.is_dir():
        continue

    for p in sorted(folder.rglob("*")):

        if (
            p.is_file()
            and p.suffix.lower() in [".csv", ".json"]
            and p.stat().st_size <= 2*1024*1024
        ):

            package[
                "04_Previous_Results/"
                + p.relative_to(ROOT).as_posix()
            ] = p

# Save final figure inventory

inv = OUT / "Final_Publication_Inventory.csv"

pd.DataFrame(inventory).to_csv(
    inv,
    index=False,
    encoding="utf-8-sig"
)

package["Final_Publication_Inventory.csv"] = inv

report = {
    "status": "READY_FOR_FINAL_REVIEW",
    "revised_figures": 21,
    "revised_figure_files": 63,
    "original_figures": 52,
    "original_figure_files": 150,
    "total_figure_files": 213,
    "geotiffs": 113,
    "model_rerun": False,
    "original_data_modified": False,
    "excluded_large_tables": excluded_large_tables,
    "visual_review_completed": False,
    "field_validation_available": False
}

rp = OUT / "Final_Publication_Report.json"

rp.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

package["Final_Publication_Report.json"] = rp

# Create compact review and manuscript package

ZIP = OUT / "Sungun_Final_Publication_Review.zip"

with zipfile.ZipFile(
    ZIP,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=5
) as z:

    for name, p in sorted(package.items()):

        z.write(p, name)

with zipfile.ZipFile(ZIP) as z:

    assert z.testzip() is None

    assert len(z.namelist()) == len(package)

h = hashlib.sha256()

with ZIP.open("rb") as f:

    for chunk in iter(
        lambda: f.read(1024*1024), b""
    ):
        h.update(chunk)

print("\n" + "="*65)
print("FINAL PUBLICATION PACKAGE: PASS")
print("REVISED FIGURES:", len(figures))
print("PACKAGED FILES:", len(package))
print("ZIP SIZE MB:", round(ZIP.stat().st_size/1e6, 2))
print("SHA256:", h.hexdigest())
print("ZIP:", ZIP)
print("NO MODEL RERUN")
print("READY FOR R32")
print("="*65)
