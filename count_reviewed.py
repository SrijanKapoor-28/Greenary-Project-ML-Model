
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "image_type_dataset" / "reviewed"

for folder_name in ["non_satellite", "rejected", "unsure"]:
    folder = BASE / folder_name

    if folder.exists():
        images = [
            p for p in folder.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        ]
        print(f"{folder_name}: {len(images)} images")
    else:
        print(f"{folder_name}: folder not found")
