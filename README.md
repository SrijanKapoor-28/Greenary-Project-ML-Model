# 🌿 Greenary Detection & Analysis System

An AI-powered satellite image analysis system that detects and measures greenery using Deep Learning and Computer Vision. The project analyzes satellite imagery to estimate vegetation coverage and compare environmental changes between two images of the same location.

## 📌 Overview

Greenary Detection is a Flask-based web application that uses deep learning models to identify vegetation in satellite images and calculate the percentage of green cover.

The system focuses on detecting:
- 🌳 Trees
- 🌱 Grass
- 🌿 Shrubs
- 🌲 Parks and other green spaces

It also provides image comparison functionality to analyze changes in greenery over time.

## ✨ Key Features

### 1. Greenery Detection
- Uses a U-Net-based image segmentation model.
- Identifies vegetation at the pixel level.
- Calculates the percentage of greenery in an uploaded satellite image.
- Generates visual segmentation results.

### 2. Satellite Image Classification
- Uses a ResNet18-based classification model.
- Checks whether an uploaded image is satellite imagery.
- Helps prevent non-satellite photographs from being incorrectly analyzed.

### 3. Greenery Comparison
- Compares two satellite images of the same location.
- Uses ORB feature matching for image alignment.
- Identifies greenery gained and lost.
- Calculates the difference in greenery percentage.

### 4. Web Interface
- Built using Flask.
- Allows users to upload satellite images.
- Displays greenery analysis results.
- Provides visual comparison reports.

## 🧠 Machine Learning Models

| Model | Purpose |
|---|---|
| U-Net | Vegetation segmentation |
| ResNet18 | Satellite image classification |
| ORB | Image feature detection and alignment |

### U-Net Segmentation

U-Net is a convolutional neural network architecture designed for image segmentation.

It predicts vegetation at the pixel level, allowing the system to distinguish green areas from non-vegetated regions.

### ResNet18 Classifier

ResNet18 is used to classify images into:
- Satellite
- Non-Satellite

This acts as an input validation mechanism before greenery analysis.

## 🛠️ Tech Stack

| Technology | Usage |
|---|---|
| Python | Core programming |
| PyTorch | Deep learning |
| Flask | Backend and web application |
| OpenCV | Image processing and alignment |
| NumPy | Numerical operations |
| Pillow | Image handling |
| HTML, CSS, JavaScript | Frontend |

## 📂 Project Structure

```text
Greenary Project/
│
├── app.py
├── unet_predictor.py
├── image_comparison.py
├── environmental_impact.py
│
├── templates/
├── static/
│
├── greenery_unet_v4.pth
├── satellite_classifier.pth
│
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: The structure above is representative. Your actual folders and model filenames may differ.*

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

### 2. Navigate to the project directory

```bash
cd YOUR_REPOSITORY
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

## 📊 How It Works

```text
       Satellite Image
              |
              v
     Image Upload (Flask)
              |
              v
    Satellite Classification
              |
       +------+------+
       |             |
    Satellite    Non-Satellite
       |             |
       v             v
  U-Net Model      Reject
       |
       v
 Vegetation Segmentation
       |
       v
 Greenery Percentage
       |
       v
   Analysis Report
```

For image comparison, two satellite images are aligned using ORB before calculating greenery changes.

## 🎯 Project Objectives

- Automate greenery detection using deep learning.
- Estimate vegetation coverage from satellite imagery.
- Analyze changes in green cover over time.
- Explore the application of computer vision in environmental monitoring.
- Develop an accessible web-based environmental analysis tool.

## 🚀 Future Improvements

- Improve segmentation accuracy using larger and more diverse datasets.
- Add support for more satellite imagery sources.
- Optimize inference speed.
- Introduce geographical mapping and location-based analysis.
- Develop historical greenery monitoring and reporting.

## 👨‍💻 Author

**Srijan Kapoor**

GitHub: [SrijanKapoor-28](https://github.com/SrijanKapoor-28)

---

*Built with Python, PyTorch, Flask and Computer Vision.* 🌱