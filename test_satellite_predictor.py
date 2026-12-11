
from PIL import Image
from satellite_predictor import predict_satellite

image = Image.open(r"deepglobe\train\266_sat.jpg")
result = predict_satellite(image)

print("Prediction:", result["label"])
print("Confidence:", f'{result["confidence"] * 100:.2f}%')
