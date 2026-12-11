from pathlib import Path

import json

import shutil

import uuid

from environmental_impact import analyze_environmental_impact

from unet_predictor import predict_greenery as predict_unet_greenery, DEFAULT_THRESHOLD

import numpy as np

from PIL import Image, ImageOps, UnidentifiedImageError

from flask import (

    Flask, request, render_template_string, url_for,

    send_from_directory, abort

)



from satellite_predictor import predict_satellite

from image_comparison import compare_satellite_images







# ---------------- CONFIGURATION ----------------



app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "uploads"

COMPARISON_FOLDER = UPLOAD_FOLDER / "comparisons"



UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

COMPARISON_FOLDER.mkdir(parents=True, exist_ok=True)



app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024



THRESHOLD = DEFAULT_THRESHOLD

MIN_SATELLITE_CONFIDENCE = 0.70

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}





# ---------------- IMAGE HELPERS ----------------



def is_nearly_black(image, threshold=10, black_ratio=0.98):

    array = np.asarray(image.convert("RGB"), dtype=np.uint8)

    brightness = array.mean(axis=2)

    dark_ratio = np.mean(brightness <= threshold)

    print(f"Dark pixel ratio: {dark_ratio * 100:.2f}%")

    return dark_ratio >= black_ratio





def read_uploaded_image(upload):

    if upload is None or not upload.filename:

        raise ValueError("Please select an image.")



    extension = Path(upload.filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:

        raise ValueError("Unsupported file type. Use JPG, PNG, WEBP or TIFF.")



    upload.stream.seek(0)

    with Image.open(upload.stream) as source:

        source.load()

        image = ImageOps.exif_transpose(source).convert("RGB")



    if image.width < 32 or image.height < 32:

        raise ValueError("Image is too small. Upload an image at least 32 × 32 pixels.")



    if is_nearly_black(image):

        raise ValueError("The uploaded image is almost completely black or too dark.")



    return image





def classify_satellite(image):

    classification = predict_satellite(image)

    label = str(classification["label"]).lower()

    confidence = float(classification["confidence"])



    if label != "satellite":

        raise ValueError(

            f"Image classified as '{label}', not satellite imagery "

            f"({confidence * 100:.2f}% confidence)."

        )



    if confidence < MIN_SATELLITE_CONFIDENCE:

        raise ValueError(

            f"Satellite classification is uncertain ({confidence * 100:.2f}%). "

            "Please upload a clearer image."

        )



    return confidence





# ---------------- U-NET V4 GREENERY PREDICTION ----------------



def predict_greenery(image):

    """Run U-Net v4 and return its full-resolution mask and percentage."""

    mask, percentage = predict_unet_greenery(image, threshold=THRESHOLD)

    return mask, percentage





# ---------------- HTML FRONTEND ----------------



HTML_PAGE = r"""

<!DOCTYPE html>

<html lang="en">

<head>

<meta charset="UTF-8">

<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>Greenery Detection AI</title>

<style>

:root{--green:#187447;--dark:#105c36;--bg:#f0f7f1;--ink:#203328;--muted:#64736a;--line:#dce9df}

*{box-sizing:border-box}

body{margin:0;padding:28px 15px 50px;font-family:Arial,sans-serif;background:var(--bg);color:var(--ink)}

.container{max-width:1050px;margin:15px auto;padding:28px;background:#fff;border-radius:17px;box-shadow:0 5px 22px rgba(0,0,0,.07)}

h1{text-align:center;color:var(--green);margin-top:0}

.description{text-align:center;color:var(--muted);line-height:1.6}

.tabs{display:flex;gap:10px;margin:25px 0}

.tab{flex:1;padding:13px;border:1px solid var(--line);border-radius:9px;background:#f5faf6;color:var(--ink);font-weight:bold;cursor:pointer}

.tab.active{background:var(--green);color:white;border-color:var(--green)}

.panel{display:none}.panel.active{display:block}

.upload-grid,.image-grid,.metric-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}

.upload-box{padding:17px;border:1px dashed #73a987;border-radius:11px;background:#f7fbf8}

label{display:block;font-weight:bold;margin-bottom:10px}

input[type=file]{width:100%}

button.submit{width:100%;padding:14px;margin-top:17px;background:var(--green);color:white;border:0;border-radius:8px;font-size:16px;font-weight:bold;cursor:pointer}

button.submit:hover{background:var(--dark)}

.card{margin-top:21px;padding:19px;border:1px solid var(--line);border-radius:12px}

.metric{padding:16px;background:#f5faf6;border:1px solid var(--line);border-radius:10px}

.metric-label{font-size:13px;color:var(--muted)}

.metric-value{font-size:27px;font-weight:bold;color:var(--green);margin-top:7px}

.preview{display:block;width:100%;height:auto;max-height:440px;object-fit:contain;background:#f3f5f3;border-radius:8px}

.note{font-size:13px;color:var(--muted);line-height:1.5}

.error{margin-top:18px;padding:14px;background:#fff0f0;color:#8b1e1e;border-radius:8px;overflow-wrap:anywhere}

.success{margin-top:18px;padding:14px;background:#edf8ef;color:#145b35;border-radius:8px;line-height:1.5}

.bar{height:11px;background:#e7eee8;border-radius:20px;overflow:hidden}.bar span{height:100%;display:block;background:#23965b}

table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:10px;border-bottom:1px solid var(--line)}

.actions{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.impact-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.impact-item{padding:14px;background:#f7fbf8;border:1px solid var(--line);border-radius:10px}
.impact-status{font-size:12px;font-weight:bold;color:var(--green);margin:6px 0}
.recommendations{padding-left:21px;line-height:1.65}
@media(max-width:650px){.impact-grid{grid-template-columns:1fr}}

.download{display:block;margin-top:8px;padding:12px;border-radius:8px;background:var(--green);color:white;text-decoration:none;text-align:center}

@media(max-width:650px){.container{padding:17px}.upload-grid,.image-grid,.metric-grid,.actions{grid-template-columns:1fr}.tabs{flex-direction:column}}

</style>

</head>

<body>

<div class="container">

<h1>Greenery Detection AI</h1>

<p class="description">Estimate visible vegetation and compare satellite images of the same location over time.</p>



<div class="tabs">

<button type="button" class="tab active" data-tab="single">Single Image Analysis</button>

<button type="button" class="tab" data-tab="compare">Compare Two Images</button>

</div>



<section id="single" class="panel active">

<h2>Analyze one satellite image</h2>

<p class="note">Upload one satellite image to estimate its greenery percentage.</p>

<form method="POST" action="/" enctype="multipart/form-data">

<div class="upload-box"><label>Satellite image</label><input type="file" name="image" accept="image/*" required></div>

<button class="submit" type="submit">Analyze Image</button>

</form>

{% if error %}<div class="error"><b>Unable to analyze image:</b><br>{{error}}</div>{% endif %}

{% if result is not none %}

<div class="card">

<h2>Estimated greenery: {{'%.2f'|format(result)}}%</h2>

<p>Satellite classifier confidence: {{'%.2f'|format(confidence*100)}}%</p>

{% if image_url %}<div class="image-grid"><div><b>Original image</b><img class="preview" src="{{image_url}}" alt="Uploaded image"></div>{% if mask_url %}<div><b>U-Net greenery mask</b><img class="preview" src="{{mask_url}}" alt="Predicted greenery mask"><p class="note">White = detected greenery; black = other land cover.</p></div>{% endif %}</div>{% endif %}

<p class="note">File: {{filename}} · {{dimensions}}</p>

<p class="note">Model: U-Net v4 · Probability threshold: {{threshold}}. This is an AI estimate, not a verified measurement of actual vegetation.</p>

</div>

{% endif %}

</section>



<section id="compare" class="panel">

<h2>Compare two satellite images</h2>

<p class="note">Upload an older and newer image of the same location. The newer image is aligned to the older image before comparison.</p>

<form method="POST" action="/compare" enctype="multipart/form-data">

<div class="upload-grid">

<div class="upload-box"><label>Older satellite image</label><input type="file" name="old_image" accept="image/*" required><p class="note">Earlier capture</p></div>

<div class="upload-box"><label>Newer satellite image</label><input type="file" name="new_image" accept="image/*" required><p class="note">Later capture</p></div>

</div>



<button class="submit" type="submit">Compare Satellite Images</button>

</form>

{% if compare_error %}<div class="error"><b>Comparison failed:</b><br>{{compare_error}}</div>{% endif %}

{% if c %}

<div class="card">

<h2>Comparison summary</h2>

<div class="metric-grid">

<div class="metric"><div class="metric-label">Older image greenery</div><div class="metric-value">{{'%.2f'|format(c.old_greenery)}}%</div></div>

<div class="metric"><div class="metric-label">Newer image greenery</div><div class="metric-value">{{'%.2f'|format(c.new_greenery)}}%</div></div>

<div class="metric"><div class="metric-label">Difference (percentage points)</div><div class="metric-value">{{'%+.2f'|format(c.difference)}} pp</div></div>

<div class="metric"><div class="metric-label">Relative change from older image</div><div class="metric-value">{% if c.relative_change is not none %}{{'%+.2f'|format(c.relative_change)}}%{% else %}N/A{% endif %}</div></div>

</div>

<div class="success"><b>{{c.status}}</b><br>{{c.interpretation}}</div>

<h3>Greenery percentage comparison</h3>

<p class="note">Older — {{'%.2f'|format(c.old_greenery)}}%</p><div class="bar"><span style="width:{{c.old_greenery}}%"></span></div>

<p class="note">Newer — {{'%.2f'|format(c.new_greenery)}}%</p><div class="bar"><span style="width:{{c.new_greenery}}%"></span></div>

</div>



<div class="card" id="environmental-impact">

<h2>Environmental Impact Analysis</h2>

<p class="note">A qualitative interpretation of the detected vegetation-cover change. These are potential effects, not direct environmental measurements.</p>

<div class="success"><b>{{c.environment.headline}}</b><br>{{c.environment.summary}}</div>

<h3>Potential environmental effects</h3>

<div class="impact-grid">

{% for item in c.environment.indicators %}

  <div class="impact-item">

    <b>{{item.name}}</b>

    <div class="impact-status">{{item.status}}</div>

    <p class="note">{{item.detail}}</p>

  </div>

{% endfor %}

</div>

<h3>Recommended actions</h3>

<ul class="recommendations">

{% for recommendation in c.environment.recommendations %}

  <li>{{recommendation}}</li>

{% endfor %}

</ul>

<p class="note"><b>Important limitations:</b> {{c.environment.limitations}}</p>

</div>




<div class="card"><h2>Uploaded images</h2><div class="image-grid">

<div><b>Older image</b><img class="preview" src="{{c.old_url}}" alt="Older image"><p class="note">{{c.old_name}} · {{c.old_dimensions}}</p></div>

<div><b>Newer image</b><img class="preview" src="{{c.new_url}}" alt="Newer image"><p class="note">{{c.new_name}} · {{c.new_dimensions}}</p></div>

</div></div>



<div class="card"><h2>Vegetation change overlay</h2>

<p class="note"><b style="color:#d33">Red:</b> vegetation detected in older but not newer image (potential loss). <b style="color:#159447">Green:</b> vegetation detected in newer but not older image (potential gain).</p>

<img class="preview" src="{{c.overlay_url}}" alt="Vegetation change overlay"></div>



<div class="card"><h2>Individual greenery masks</h2><p class="note">White = predicted vegetation; black = predicted non-vegetation.</p>

<div class="image-grid"><div><b>Older mask</b><img class="preview" src="{{c.old_mask_url}}" alt="Older greenery mask"></div>

<div><b>Newer mask</b><img class="preview" src="{{c.new_mask_url}}" alt="Newer greenery mask"></div></div></div>



<div class="card"><h2>Detailed change metrics</h2><table>

<tr><th>Metric</th><th>Result</th></tr>

<tr><td>Vegetation lost pixels</td><td>{{'{:,}'.format(c.lost)}}</td></tr>

<tr><td>Vegetation gained pixels</td><td>{{'{:,}'.format(c.gained)}}</td></tr>

<tr><td>Net pixel difference (gain − loss)</td><td>{{'{:+,}'.format(c.gained-c.lost)}}</td></tr>

<tr><td>Feature-match inlier ratio</td><td>{{'%.3f'|format(c.alignment)}} ({{'%.1f'|format(c.alignment*100)}}%)</td></tr>

<tr><td>Older classifier confidence</td><td>{{'%.2f'|format(c.old_conf*100)}}%</td></tr>

<tr><td>Newer classifier confidence</td><td>{{'%.2f'|format(c.new_conf*100)}}%</td></tr>

</table>

<p class="note">The inlier ratio indicates the proportion of feature matches accepted by RANSAC; it does not guarantee perfect geographic alignment. Pixel counts are not square metres.</p>

</div>



<div class="card"><h2>Download results</h2><div class="actions">

<a class="download" href="{{c.overlay_download}}">Download change overlay</a>

<a class="download" href="{{c.old_mask_download}}">Download older mask</a>

<a class="download" href="{{c.new_mask_download}}">Download newer mask</a>

<a class="download" href="{{c.report_download}}">Download JSON report</a>

</div></div>

{% endif %}

</section>

</div>

<script>

document.querySelectorAll(".tab").forEach(button=>button.addEventListener("click",()=>{

 document.querySelectorAll(".tab").forEach(x=>x.classList.remove("active"));

 document.querySelectorAll(".panel").forEach(x=>x.classList.remove("active"));

 button.classList.add("active");

 document.getElementById(button.dataset.tab).classList.add("active");

}));

{% if c or compare_error %}document.querySelector('[data-tab="compare"]').click();{% endif %}

</script>

</body></html>

"""





def empty_context():

    return {

        "result": None, "error": None, "confidence": None,

        "image_url": None, "mask_url": None, "filename": None, "dimensions": None,

        "c": None, "compare_error": None,

    }





# ---------------- SINGLE IMAGE ROUTE ----------------



@app.route("/", methods=["GET", "POST"])

def index():

    context = empty_context()



    if request.method == "POST":

        try:

            uploaded_file = request.files.get("image")

            image = read_uploaded_image(uploaded_file)



            print("\n--- Uploaded Image Diagnostics ---")

            print("Filename:", uploaded_file.filename)

            print("Dimensions:", image.size)

            print("RGB channel ranges:", image.getextrema())



            confidence = classify_satellite(image)

            filename = f"{uuid.uuid4().hex}.jpg"

            mask_filename = f"{uuid.uuid4().hex}_mask.png"

            image.save(UPLOAD_FOLDER / filename, format="JPEG", quality=95)



            greenery_mask, greenery_percentage = predict_greenery(image)

            Image.fromarray((greenery_mask * 255).astype(np.uint8)).save(

                UPLOAD_FOLDER / mask_filename, format="PNG"

            )



            context.update({

                "result": greenery_percentage,

                "confidence": confidence,

                "image_url": url_for("uploaded_file", filename=filename),

                "mask_url": url_for("uploaded_file", filename=mask_filename),

                "filename": uploaded_file.filename,

                "dimensions": f"{image.width} × {image.height}",

            })



        except (UnidentifiedImageError, OSError, ValueError, KeyError) as exc:

            context["error"] = str(exc)

        except Exception:

            app.logger.exception("Unexpected single-image prediction error")

            context["error"] = "Unexpected prediction error. Check the terminal for details."



    context["threshold"] = THRESHOLD

    return render_template_string(HTML_PAGE, **context)





# ---------------- TWO-IMAGE COMPARISON ROUTE ----------------



@app.route("/compare", methods=["POST"])

def compare_route():

    context = empty_context()

    comparison_id = uuid.uuid4().hex

    result_folder = COMPARISON_FOLDER / comparison_id



    try:

        old_upload = request.files.get("old_image")

        new_upload = request.files.get("new_image")





        old_image = read_uploaded_image(old_upload)

        new_image = read_uploaded_image(new_upload)



        # Keep the existing satellite classifier and validate BOTH images.

        old_confidence = classify_satellite(old_image)

        new_confidence = classify_satellite(new_image)



        result_folder.mkdir(parents=True, exist_ok=False)

        old_path = result_folder / "older.jpg"

        new_path = result_folder / "newer.jpg"



        old_image.save(old_path, format="JPEG", quality=95)

        new_image.save(new_path, format="JPEG", quality=95)



        # Reuses your tested image_comparison.py module.

        generated = compare_satellite_images(str(old_path), str(new_path))



        # image_comparison.py currently writes these files in the project

        # working directory. Copy each output into a unique result folder.

        output_names = (

            "comparison_result.png",

            "old_greenery_mask.png",

            "new_greenery_mask.png",

        )

        for name in output_names:

            source = BASE_DIR / name

            if not source.exists():

                source = Path.cwd() / name

            if not source.exists():

                raise RuntimeError(f"Expected comparison output was not created: {name}")

            destination = result_folder / name

            if source.resolve() != destination.resolve():

                shutil.copy2(source, destination)



        old_pct = float(generated["old_greenery"])

        new_pct = float(generated["new_greenery"])

        difference = float(generated["difference"])

        relative_change = (difference / old_pct * 100) if old_pct > 0 else None

        environmental = analyze_environmental_impact(

            old_pct,

            new_pct,

            generated["vegetation_gained_pixels"],

            generated["vegetation_lost_pixels"],

        )

        if difference > 0:

            status = "Greenery increased"

            interpretation = f"Estimated greenery increased by {difference:.2f} percentage points."

        elif difference < 0:

            status = "Greenery decreased"

            interpretation = f"Estimated greenery decreased by {abs(difference):.2f} percentage points."

        else:

            status = "No measured change"

            interpretation = "The model returned the same greenery percentage for both images."



        report = {

            "older_image": {

                "filename": old_upload.filename,

                "dimensions": [old_image.width, old_image.height],

                "satellite_classifier_confidence": round(old_confidence, 4),

                "greenery_percentage": old_pct,

            },

            "newer_image": {

                "filename": new_upload.filename,

                "dimensions": [new_image.width, new_image.height],

                "satellite_classifier_confidence": round(new_confidence, 4),

                "greenery_percentage": new_pct,

            },

            "change": {

                "difference_percentage_points": difference,

                "relative_change_percent": (

                    round(relative_change, 2) if relative_change is not None else None

                ),

                "status": status,

                "vegetation_lost_pixels": int(generated["vegetation_lost_pixels"]),

                "vegetation_gained_pixels": int(generated["vegetation_gained_pixels"]),

            },

            "alignment": {

                "feature_match_inlier_ratio": float(generated["alignment_quality"])

            },

            "environmental_impact": environmental,





            "caveat": (

                "Experimental AI estimate. Pixel counts are not physical area measurements. "

                "Image alignment and segmentation can introduce errors."

            ),

        }



        report_path = result_folder / "comparison_report.json"

        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")



        def result_url(filename):

            return url_for(

                "comparison_file",

                comparison_id=comparison_id,

                filename=filename,

            )



        context["c"] = {

            "old_greenery": old_pct,

            "new_greenery": new_pct,

            "difference": difference,

            "relative_change": relative_change,

            "status": status,

            "interpretation": interpretation,

            "lost": int(generated["vegetation_lost_pixels"]),

            "gained": int(generated["vegetation_gained_pixels"]),

            "alignment": float(generated["alignment_quality"]),

            "old_conf": old_confidence,

            "new_conf": new_confidence,

            "environment": environmental,





            "old_name": old_upload.filename,

            "new_name": new_upload.filename,

            "old_dimensions": f"{old_image.width} × {old_image.height}",

            "new_dimensions": f"{new_image.width} × {new_image.height}",

            "old_url": result_url("older.jpg"),

            "new_url": result_url("newer.jpg"),

            "overlay_url": result_url("comparison_result.png"),

            "old_mask_url": result_url("old_greenery_mask.png"),

            "new_mask_url": result_url("new_greenery_mask.png"),

            "overlay_download": result_url("comparison_result.png") + "?download=1",

            "old_mask_download": result_url("old_greenery_mask.png") + "?download=1",

            "new_mask_download": result_url("new_greenery_mask.png") + "?download=1",

            "report_download": result_url("comparison_report.json") + "?download=1",

        }



    except (UnidentifiedImageError, OSError, ValueError, KeyError, RuntimeError) as exc:

        app.logger.exception("Satellite comparison failed")

        context["compare_error"] = str(exc)

    except Exception:

        app.logger.exception("Unexpected satellite comparison error")

        context["compare_error"] = "Unexpected comparison error. Check the terminal for details."



    return render_template_string(HTML_PAGE, **context)





# ---------------- SERVE UPLOADED / RESULT FILES ----------------



@app.route("/uploads/<filename>")

def uploaded_file(filename):

    return send_from_directory(str(UPLOAD_FOLDER), filename)





@app.route("/comparison-files/<comparison_id>/<filename>")

def comparison_file(comparison_id, filename):

    allowed_files = {

        "older.jpg", "newer.jpg", "comparison_result.png",

        "old_greenery_mask.png", "new_greenery_mask.png",

        "comparison_report.json",

    }

    if not comparison_id.isalnum() or filename not in allowed_files:

        abort(404)



    folder = COMPARISON_FOLDER / comparison_id

    if not folder.is_dir():

        abort(404)



    return send_from_directory(

        str(folder),

        filename,

        as_attachment=(request.args.get("download") == "1"),

    )

# ---------------- RUN APP ----------------

if __name__ == "__main__":

    app.run(debug=True, use_reloader=False)
