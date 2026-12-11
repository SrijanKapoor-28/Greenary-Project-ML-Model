
from pathlib import Path
from shutil import copy2
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import messagebox
import json

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "image_type_dataset" / "incoming_review" / "non_satellite"
REVIEWED = ROOT / "image_type_dataset" / "reviewed"

DESTINATIONS = {
    "k": REVIEWED / "non_satellite",
    "r": REVIEWED / "rejected",
    "u": REVIEWED / "unsure",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
STATE_FILE = REVIEWED / "review_decisions.json"

for folder in DESTINATIONS.values():
    folder.mkdir(parents=True, exist_ok=True)

REVIEWED.mkdir(parents=True, exist_ok=True)


def load_decisions():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


decisions = load_decisions()

images = sorted(
    p for p in SOURCE.iterdir()
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
) if SOURCE.exists() else []

index = 0
photo = None

root = tk.Tk()
root.title("Greenery AI - Image Review")
root.geometry("950x750")
root.minsize(650, 500)

heading = tk.Label(
    root,
    text="Review Non-Satellite Images",
    font=("Arial", 18, "bold")
)
heading.pack(pady=10)

filename_label = tk.Label(root, text="", font=("Arial", 10))
filename_label.pack()

image_label = tk.Label(root, text="Loading images...")
image_label.pack(fill="both", expand=True, padx=15, pady=10)

status_label = tk.Label(root, text="", font=("Arial", 11))
status_label.pack(pady=5)

instructions = tk.Label(
    root,
    text=(
        "K = Keep as non-satellite | "
        "R = Reject | U = Unsure | "
        "Right Arrow = Skip"
    ),
    font=("Arial", 10)
)
instructions.pack(pady=8)


def save_decisions():
    STATE_FILE.write_text(
        json.dumps(decisions, indent=2),
        encoding="utf-8"
    )


def show_image():
    global photo

    while index < len(images):
        path = images[index]

        # Skip images already reviewed.
        if str(path) in decisions:
            continue
        break

    if index >= len(images):
        filename_label.config(text="Review complete")
        image_label.config(
            image="",
            text="All images have been reviewed.",
            font=("Arial", 16)
        )
        status_label.config(
            text=f"Total images found: {len(images)}"
        )
        return

    path = images[index]

    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            img.thumbnail((850, 530))
            photo = ImageTk.PhotoImage(img)

        image_label.config(image=photo, text="")
        filename_label.config(text=path.name)
        status_label.config(
            text=f"Image {index + 1} of {len(images)}"
        )

    except Exception as exc:
        decisions[str(path)] = "invalid"
        save_decisions()
        next_image()
        print("Could not open:", path.name, exc)


def decide(key):
    global index

    if index >= len(images):
        return

    path = images[index]

    if str(path) in decisions:
        next_image()
        return

    destination = DESTINATIONS[key]

    try:
        # Copy; never delete or modify the original.
        target = destination / path.name

        if target.exists():
            target = destination / f"{path.stem}_{index}{path.suffix}"

        copy2(path, target)

        decisions[str(path)] = {
            "decision": key,
            "saved_to": str(target)
        }
        save_decisions()

        next_image()

    except OSError as exc:
        messagebox.showerror("File error", str(exc))


def next_image():
    global index
    index += 1
    show_image()


def skip_image(event=None):
    next_image()


def keep_image(event=None):
    decide("k")


def reject_image(event=None):
    decide("r")


def unsure_image(event=None):
    decide("u")


button_frame = tk.Frame(root)
button_frame.pack(pady=12)

tk.Button(
    button_frame, text="Keep (K)",
    command=keep_image, width=15
).pack(side="left", padx=5)

tk.Button(
    button_frame, text="Reject (R)",
    command=reject_image, width=15
).pack(side="left", padx=5)

tk.Button(
    button_frame, text="Unsure (U)",
    command=unsure_image, width=15
).pack(side="left", padx=5)

tk.Button(
    button_frame, text="Skip →",
    command=skip_image, width=12
).pack(side="left", padx=5)

root.bind("<k>", keep_image)
root.bind("<K>", keep_image)
root.bind("<r>", reject_image)
root.bind("<R>", reject_image)
root.bind("<u>", unsure_image)
root.bind("<U>", unsure_image)
root.bind("<Right>", skip_image)

if not images:
    messagebox.showwarning(
        "No images",
        f"No supported images found in:\n{SOURCE}"
    )
else:
    show_image()

root.mainloop()
