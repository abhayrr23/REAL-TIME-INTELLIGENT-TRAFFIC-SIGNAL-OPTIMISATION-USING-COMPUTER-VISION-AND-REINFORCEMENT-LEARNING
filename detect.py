"""
Vehicle detection + counting per approach zone, optionally feeding the
trained Q-learning agent to recommend signal phases.

Examples:
  python detect.py --video videos/traffic.mp4                       # background subtraction
  python detect.py --video videos/traffic.mp4 --yolo                # YOLOv8 (pip install ultralytics)
  python detect.py --video videos/traffic.mp4 --qtable results/q_table.npy

Zones: the frame is split vertically. Left half = North-South approach,
right half = East-West approach. Edit ZONE_SPLIT for your camera angle.
"""
import argparse
import csv
import cv2
import numpy as np
from traffic_env import encode_state, MIN_GREEN_STEPS, STEP_SECONDS

VEHICLE_CLASSES = {2, 3, 5, 7}      # COCO: car, motorcycle, bus, truck
MIN_AREA = 400                      # ignore tiny blobs (background subtraction)
ZONE_SPLIT = 0.5


def make_detector(use_yolo):
    if use_yolo:
        try:
            from ultralytics import YOLO
            return "yolo", YOLO("yolov8n.pt")
        except Exception as e:
            print(f"YOLO unavailable ({e}); using background subtraction instead.")
    return "mog", cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=40, detectShadows=True)


def detect(kind, model, frame):
    boxes = []
    if kind == "yolo":
        for b in model(frame, verbose=False)[0].boxes:
            if int(b.cls[0]) in VEHICLE_CLASSES:
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                boxes.append((x1, y1, x2 - x1, y2 - y1))
    else:
        mask = model.apply(frame, learningRate=0.0005)
        mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= MIN_AREA]
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="results/annotated.mp4")
    ap.add_argument("--csv", default="results/counts.csv")
    ap.add_argument("--yolo", action="store_true")
    ap.add_argument("--qtable", default=None, help="path to q_table.npy")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    kind, model = make_detector(args.yolo)
    Q = np.load(args.qtable) if args.qtable else None

    phase, steps_in_phase = 0, 0
    decision_every = int(fps * STEP_SECONDS)
    split_x = int(w * ZONE_SPLIT)
    rows, frame_no = [], 0

    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and frame_no >= args.max_frames):
            break
        counts = [0, 0]
        for (x, y, bw, bh) in detect(kind, model, frame):
            zone = 0 if x + bw / 2 < split_x else 1
            counts[zone] += 1
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

        if Q is not None and frame_no % decision_every == 0 and frame_no > 0:
            s = encode_state(counts[0], counts[1], phase, steps_in_phase)
            if int(np.argmax(Q[s])) == 1 and steps_in_phase >= MIN_GREEN_STEPS:
                phase, steps_in_phase = 1 - phase, 0
            else:
                steps_in_phase += 1

        cv2.line(frame, (split_x, 0), (split_x, h), (255, 255, 0), 1)
        cv2.putText(frame, f"NS zone: {counts[0]}   EW zone: {counts[1]}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if Q is not None:
            cv2.putText(frame, f"Agent green: {'North-South' if phase == 0 else 'East-West'}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
        writer.write(frame)
        rows.append([frame_no, round(frame_no / fps, 2), counts[0], counts[1], phase])
        frame_no += 1

    cap.release(); writer.release()
    with open(args.csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s", "ns_count", "ew_count", "agent_phase"])
        wr.writerows(rows)
    print(f"Processed {frame_no} frames -> {args.out}, {args.csv}")


if __name__ == "__main__":
    main()
