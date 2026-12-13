from ultralytics import YOLO

model = YOLO("yolo26n.pt")
video = "data/raw/9826959-uhd_3840_2160_30fps.mp4"
for frame, result in enumerate(model(video, save=True, imgsz=640, stream=True)):
    print(frame, len(result.boxes))