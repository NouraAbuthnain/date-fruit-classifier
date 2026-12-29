"""Bonus: live camera test. Webcam -> frame -> ONNX model -> variety name on the frame.

Run:  python camera.py   and press Q in the camera window to stop.
Needs date_classifier.onnx and labels.json, both created by the notebook.
"""
import cv2
from PIL import Image

from app import classify          # same model and same photo preparation as the web app

cap = cv2.VideoCapture(0)         # 0 = default webcam
if not cap.isOpened():
    raise SystemExit("Could not open the camera. Close other apps that use it and try again.")

print("Camera is on. Press Q in the camera window to stop.")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)      # OpenCV gives BGR, the model needs RGB
    scores = classify(Image.fromarray(rgb))
    name = max(scores, key=scores.get)

    text = f"{name}  {scores[name] * 100:.0f}%"
    cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Date Variety Classifier", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
