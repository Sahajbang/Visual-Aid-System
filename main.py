import cv2
import numpy as np
import torch
from ultralytics import YOLO
import pyttsx3
import threading
import queue
import time
from collections import deque
import os

from depth_anything_v2.dpt import DepthAnythingV2


class OptimizedVisualAid:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        print("Using device:", self.device)

        # YOLO
        self.yolo_model = YOLO("yolov8n.pt")
        self.yolo_device = 0 if self.device.type == "cuda" else "cpu"

        if self.device.type == "cuda":
            self.yolo_model.to(self.device)

        # Depth
        self.depth_model = DepthAnythingV2(
            encoder="vitl",
            features=256,
            out_channels=[256, 512, 1024, 1024]
        )

        checkpoint = os.path.join("checkpoints", "depth_anything_v2_vitl.pth")
        self.depth_model.load_state_dict(torch.load(checkpoint, map_location=self.device))
        self.depth_model = self.depth_model.to(self.device).eval()

        # Queues
        self.tts_queue = queue.Queue(maxsize=8)
        self.frame_queue = queue.Queue(maxsize=2)
        self.result_queue = queue.Queue(maxsize=2)

        # Threads
        self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self.tts_thread.start()

        self.processing_thread = threading.Thread(target=self.process_frame_worker, daemon=True)
        self.processing_thread.start()

        # State
        self.process_every_n_frames = 2
        self.frame_count = 0
        self.last_results = []

        self.depth_history = deque(maxlen=2)

        self.last_tts_time = time.time() - 10
        self.last_spoken_text = None

        self.announce_interval_s = 3.0
        self.latest_announce_text = None
        self.last_announce_time = 0.0

        self.last_depth = None
        self.last_depth_p5 = None
        self.last_depth_p95 = None

    # ---------------- TTS FIXED ----------------
    def _tts_worker(self):
        while True:
            try:
                text = self.tts_queue.get(timeout=5)

                if text is None:
                    break

                print("[TTS]:", text)

                # FIX: reinitialize engine every time
                engine = pyttsx3.init()
                engine.setProperty('rate', 190)

                engine.say(text)
                engine.runAndWait()

                del engine

                self.last_tts_time = time.time()
                self.last_spoken_text = text

                self.tts_queue.task_done()

            except queue.Empty:
                continue

    def speak(self, text, force=False):
        current_time = time.time()

        if not force:
            if current_time - self.last_tts_time < 1.5:
                return
            if text == self.last_spoken_text:
                return

        try:
            if force:
                while not self.tts_queue.empty():
                    try:
                        self.tts_queue.get_nowait()
                        self.tts_queue.task_done()
                    except:
                        break

            self.tts_queue.put_nowait(text)

        except queue.Full:
            pass

    # ---------------- AI THREAD ----------------
    def process_frame_worker(self):
        while True:
            try:
                frame = self.frame_queue.get(timeout=1)

                if frame is None:
                    break

                results = self._process_frame_ai(frame)

                if not self.result_queue.full():
                    self.result_queue.put_nowait(results)

                self.frame_queue.task_done()

            except queue.Empty:
                continue

    def _get_position(self, x1, x2, frame_width):
        """Determine if object is on the left, center, or right of the frame."""
        center_x = (x1 + x2) / 2
        third = frame_width / 3

        if center_x < third:
            return "left"
        elif center_x < 2 * third:
            return "center"
        else:
            return "right"

    def _process_frame_ai(self, frame):
        try:
            with torch.no_grad():
                depth = self.depth_model.infer_image(frame, 308)

            self.depth_history.append(depth)

            if len(self.depth_history) > 1:
                depth = np.mean(self.depth_history, axis=0)

            self.last_depth = depth

            p5, p95 = np.percentile(depth, [5, 95])
            self.last_depth_p5 = float(p5)
            self.last_depth_p95 = float(p95)

        except Exception as e:
            print("Depth error:", e)
            depth = np.ones(frame.shape[:2]) * 0.5

        try:
            results = self.yolo_model.predict(
                frame,
                device=self.yolo_device,
                half=(self.device.type == "cuda"),
                verbose=False
            )[0]

        except Exception as e:
            print("YOLO error:", e)
            return []

        detections = []

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf[0].item()
            cls_id = int(box.cls[0].item())

            if conf < 0.5:
                continue

            label = self.yolo_model.names[cls_id]

            depth_crop = depth[y1:y2, x1:x2]
            if depth_crop.size == 0:
                continue

            # center crop
            h, w = depth_crop.shape
            center = depth_crop[int(h*0.3):int(h*0.7), int(w*0.3):int(w*0.7)]

            if center.size > 0:
                mean_depth = float(np.median(center))
            else:
                mean_depth = float(np.median(depth_crop))

            dist = self._relative_distance_meters(mean_depth)

            # position (left / center / right)
            frame_width = frame.shape[1]
            position = self._get_position(x1, x2, frame_width)

            # labels
            if dist < 0.8:
                text = f"{label}, {position}, very close, {dist:.2f} meters"
                warning = True
            elif dist < 1.8:
                text = f"{label}, {position}, close, {dist:.2f} meters"
                warning = True
            elif dist < 3.0:
                text = f"{label}, {position}, medium distance, {dist:.2f} meters"
                warning = False
            else:
                text = f"{label}, {position}, far, {dist:.2f} meters"
                warning = False

            detections.append({
                "bbox": (x1, y1, x2, y2),
                "text": text,
                "warning": warning,
                "confidence": conf
            })

        return detections

    # ---------------- DISTANCE FIXED ----------------
    def _relative_distance_meters(self, pred_depth):
        p5 = self.last_depth_p5
        p95 = self.last_depth_p95

        if p5 is None or p95 is None or (p95 - p5) < 1e-6:
            return 2.0

        norm = (p95 - pred_depth) / (p95 - p5)
        norm = np.clip(norm, 0, 1)

        #  FIXED scaling
        min_m = 0.2
        max_m = 3.0

        dist = min_m + (max_m - min_m) * (norm ** 0.9)

        return float(dist)

    # ---------------- MAIN LOOP ----------------
    def run(self):
        cap = None
        for idx in range(5):
            test_cap = cv2.VideoCapture(idx)
            if test_cap.isOpened():
                cap = test_cap
                print(f"Camera found at index {idx}")
                break
            test_cap.release()

        if cap is None:
            print("Error: No camera found (tried indices 0-4)")
            return

        print("Press Q to quit")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            self.frame_count += 1

            if self.frame_count % self.process_every_n_frames == 0:
                if not self.frame_queue.full():
                    self.frame_queue.put_nowait(frame.copy())

            try:
                self.last_results = self.result_queue.get_nowait()
            except queue.Empty:
                pass

            # speech
            if self.last_results:
                texts = [d["text"] for d in self.last_results[:2]]
                self.latest_announce_text = ". ".join(texts)
            else:
                self.latest_announce_text = "Path clear"

            now = time.time()
            if now - self.last_announce_time > self.announce_interval_s:
                self.last_announce_time = now
                self.speak(self.latest_announce_text, force=True)

            # draw
            display = frame.copy()

            for d in self.last_results:
                x1, y1, x2, y2 = d["bbox"]
                color = (0, 0, 255) if d["warning"] else (0, 255, 0)

                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                cv2.putText(display, d["text"], (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            cv2.imshow("Visual Aid", display)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        self.frame_queue.put(None)
        self.tts_queue.put(None)


if __name__ == "__main__":
    app = OptimizedVisualAid()
    app.run()