import os
import cv2
import numpy as np
import base64
import asyncio
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from ultralytics import YOLO

# ---------------- FastAPI app ----------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app.mount("/static", StaticFiles(directory=BASE_DIR), name="static")


@app.get("/", response_class=FileResponse)
async def root():
    return os.path.join(BASE_DIR, "index.html")


# -------- YOLO model --------
model = YOLO("yolov8n.pt")
class_names = model.names


@app.post("/detect-image/")
async def detect_image(file: UploadFile = File(...)):
    """Detect objects in an uploaded image."""
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    results = model(img)[0]
    boxes_xyxy = results.boxes.xyxy.cpu().numpy()
    confs = results.boxes.conf.cpu().numpy()
    clss = results.boxes.cls.cpu().numpy()

    boxes, counts = [], {}
    for box, conf, cls in zip(boxes_xyxy, confs, clss):
        label = class_names[int(cls)]
        boxes.append({
            "box": [float(b) for b in box],
            "confidence": float(conf),
            "label": label,
        })
        counts[label] = counts.get(label, 0) + 1

    return {"boxes": boxes, "counts": counts}


@app.websocket("/ws/live-feed")
async def websocket_endpoint(websocket: WebSocket):
    """Send webcam frames + detections in real time."""
    await websocket.accept()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        await websocket.send_json({"error": "Camera not available"})
        await websocket.close()
        return

    try:
        while True:
            msg = await websocket.receive_text()
            if msg != "start":
                continue

            ret, frame = cap.read()
            if not ret:
                await websocket.send_json({"error": "Failed to capture frame"})
                continue

            results = model(frame)[0]
            boxes_xyxy = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            clss = results.boxes.cls.cpu().numpy()

            detection_info = []
            counts = {}
            for box, conf, cls in zip(boxes_xyxy, confs, clss):
                label = class_names[int(cls)]
                detection_info.append({
                    "box": [float(b) for b in box],
                    "confidence": float(conf),
                    "label": label,
                })
                counts[label] = counts.get(label, 0) + 1

            # Draw boxes on the frame
            for box, conf, cls_id in zip(boxes_xyxy, confs, clss):
                x1, y1, x2, y2 = box
                cv2.rectangle(frame, (int(x1), int(y1)),
                              (int(x2), int(y2)), (0, 255, 0), 2)
                label = f"{class_names[int(cls_id)]} {conf:.2f}"
                cv2.putText(frame, label, (int(x1), int(y1) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            _, jpeg = cv2.imencode(".jpg", frame)
            frame_b64 = base64.b64encode(jpeg.tobytes()).decode("utf-8")

            await websocket.send_json({
                "frame": frame_b64,
                "counts": counts,
                "detections": detection_info,
            })

            await asyncio.sleep(0.03)  # ~30 FPS

    except WebSocketDisconnect:
        pass
    finally:
        cap.release()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
