
from pathlib import Path
from io import BytesIO
import hashlib
import json
import time

import requests
from PIL import Image, UnidentifiedImageError


# ---------------- SETTINGS ----------------

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = (
    ROOT
    / "image_type_dataset"
    / "incoming_review"
    / "non_satellite"
)

METADATA_FILE = OUTPUT_DIR / "metadata.jsonl"

TARGET_IMAGES = 300
MAX_FILE_BYTES = 10 * 1024 * 1024
MIN_WIDTH = 128
MIN_HEIGHT = 128

API_URL = "https://commons.wikimedia.org/w/api.php"

HEADERS = {
    "User-Agent": "GreeneryDetectionDatasetCollector/1.0 (educational project)"
}

SEARCH_TERMS = [
    "indoor photography",
    "people photography",
    "food photography",
    "animal photography",
    "street photography",
    "road map",
    "diagram illustration",
    "computer screenshot",
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

session = requests.Session()
session.headers.update(HEADERS)


def load_existing_hashes():
    """Avoid downloading exact duplicate image content."""
    hashes = set()

    for path in OUTPUT_DIR.glob("*"):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue

        try:
            hashes.add(
                hashlib.sha256(path.read_bytes()).hexdigest()
            )
        except OSError:
            pass

    return hashes


def search_images(term, limit=50):
    """Search Wikimedia Commons for image files."""
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {term}",
        "gsrnamespace": 6,
        "gsrlimit": min(limit, 50),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|size",
    }

    response = session.get(
        API_URL,
        params=params,
        timeout=30
    )
    response.raise_for_status()

    data = response.json()
    pages = data.get("query", {}).get("pages", {})

    return list(pages.values())


def download_image(page, existing_hashes):
    """Download, validate and save one image for review."""
    info = page.get("imageinfo", [{}])[0]

    image_url = info.get("url")
    if not image_url:
        return False

    # Skip very large source files.
    if info.get("size", 0) > MAX_FILE_BYTES:
        return False

    try:
        response = session.get(
            image_url,
            timeout=30,
            stream=True
        )
        response.raise_for_status()

        content = bytearray()

        for chunk in response.iter_content(65536):
            content.extend(chunk)

            if len(content) > MAX_FILE_BYTES:
                return False

        raw_bytes = bytes(content)
        digest = hashlib.sha256(raw_bytes).hexdigest()

        if digest in existing_hashes:
            print("Duplicate skipped:", page.get("title"))
            return False

        with Image.open(BytesIO(raw_bytes)) as source:
            source.verify()

        with Image.open(BytesIO(raw_bytes)) as source:
            image = source.convert("RGB")
            width, height = image.size

            if width < MIN_WIDTH or height < MIN_HEIGHT:
                return False

            filename = f"{digest[:16]}.jpg"
            destination = OUTPUT_DIR / filename

            image.save(
                destination,
                "JPEG",
                quality=92
            )

        existing_hashes.add(digest)

        metadata = info.get("extmetadata", {})

        record = {
            "filename": filename,
            "title": page.get("title"),
            "source_url": image_url,
            "width": width,
            "height": height,
            "sha256": digest,
            "license": metadata.get(
                "LicenseShortName", {}
            ).get("value"),
            "license_url": metadata.get(
                "LicenseUrl", {}
            ).get("value"),
            "artist": metadata.get(
                "Artist", {}
            ).get("value"),
            "review_status": "needs_manual_review",
        }

        with METADATA_FILE.open(
            "a",
            encoding="utf-8"
        ) as file:
            file.write(json.dumps(record) + "\n")

        print("Saved:", filename, "|", page.get("title"))
        return True

    except (
        requests.RequestException,
        UnidentifiedImageError,
        OSError,
        ValueError,
    ) as exc:
        print("Skipped:", page.get("title"), "|", exc)
        return False


def main():
    existing_hashes = load_existing_hashes()
    downloaded = len(list(OUTPUT_DIR.glob("*.jpg")))

    print("Output folder:", OUTPUT_DIR)
    print("Existing images:", downloaded)

    for term in SEARCH_TERMS:
        if downloaded >= TARGET_IMAGES:
            break

        print(f"\nSearching: {term}")

        try:
            pages = search_images(term)

            for page in pages:
                if downloaded >= TARGET_IMAGES:
                    break

                if download_image(page, existing_hashes):
                    downloaded += 1

                # Be polite to the public API.
                time.sleep(0.3)

        except requests.RequestException as exc:
            print("Search failed:", term, "|", exc)

    print("\nCollection finished.")
    print("Images collected:", downloaded)
    print("Review folder:", OUTPUT_DIR)
    print("Check metadata.jsonl for source and license details.")


if __name__ == "__main__":
    main()
