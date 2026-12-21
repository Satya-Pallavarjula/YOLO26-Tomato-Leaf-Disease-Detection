from ultralytics import YOLO

DATA = '/run/media/satya-pallavarjula/SSD/VS code/Leaf/datasets/tomato-leaf-disease-detectionv2icoco-c9e7c493/data.yaml'

##model = YOLO("yolo26n.pt")
model = YOLO("/run/media/satya-pallavarjula/SSD/VS code/Leaf/runs/detect/Leaf_Disease_Detection/YOLO26n/weights/best.pt")

""" model.train(
    resume=True,
    data=DATA,
    epochs=50,
    imgsz=640,
    batch=16,
    device=0,
    workers=4,
    patience=30,
    optimizer="AdamW",
    cos_lr=True,
    amp=True,
    plots=True,
    project="Leaf_Disease_Detection",
    name="YOLO26n"
)"""

model.export(format="hailo", name="hailo8l", quantize=8, imgsz=640, data=DATA, fraction=512, device=0)