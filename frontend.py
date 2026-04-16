import customtkinter as ctk
import cv2
import matplotlib
from PIL import Image
from main import OptimizedVisualAid
import numpy as np
import time
import queue
import threading

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Vision Assistant Pro — Dashboard")
        self.geometry("1280x720")

        # Grid layout: sidebar (col 0) + main content (col 1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ─── Sidebar ───────────────────────────────────────
        self.sidebar_frame = ctk.CTkFrame(self, width=250, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(6, weight=1)

        self.logo_label = ctk.CTkLabel(
            self.sidebar_frame, text="Vision Assistant",
            font=ctk.CTkFont(size=24, weight="bold")
        )
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 5))

        self.subtitle_label = ctk.CTkLabel(
            self.sidebar_frame, text="Real-Time Object & Depth Analysis",
            font=ctk.CTkFont(size=11), text_color="grey"
        )
        self.subtitle_label.grid(row=1, column=0, padx=20, pady=(0, 15))

        self.status_label = ctk.CTkLabel(
            self.sidebar_frame,
            text="⏳ Loading models — please wait…",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#FFB000"
        )
        self.status_label.grid(row=2, column=0, padx=20, pady=15)

        self.start_btn = ctk.CTkButton(
            self.sidebar_frame, text="▶  Start Camera",
            command=self.start_camera,
            font=ctk.CTkFont(weight="bold"), fg_color="#1F6AA5"
        )
        self.start_btn.grid(row=3, column=0, padx=20, pady=10)

        self.stop_btn = ctk.CTkButton(
            self.sidebar_frame, text="■  Stop Camera",
            command=self.stop_camera,
            fg_color="#C62828", hover_color="#8B0000",
            font=ctk.CTkFont(weight="bold")
        )
        self.stop_btn.grid(row=4, column=0, padx=20, pady=10)

        self.tts_var = ctk.BooleanVar(value=True)
        self.tts_switch = ctk.CTkSwitch(
            self.sidebar_frame, text="Enable Voice Alerts",
            variable=self.tts_var, font=ctk.CTkFont(weight="bold")
        )
        self.tts_switch.grid(row=5, column=0, padx=20, pady=20)

        self.info_label = ctk.CTkLabel(
            self.sidebar_frame,
            text="Powered by YOLOv8\n& Depth Anything V2",
            font=ctk.CTkFont(size=11), text_color="grey"
        )
        self.info_label.grid(row=6, column=0, padx=20, pady=20, sticky="s")

        # ─── Main Content Area ──────────────────────────────
        self.main_frame = ctk.CTkFrame(self, corner_radius=15, fg_color="#2b2b2b")
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        self.main_frame.grid_rowconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(1, weight=0)
        self.main_frame.grid_columnconfigure(0, weight=1)

        # ─── Video feeds row (camera + depth side-by-side) ──
        self.feeds_frame = ctk.CTkFrame(self.main_frame, corner_radius=10, fg_color="#2b2b2b")
        self.feeds_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 5))
        self.feeds_frame.grid_rowconfigure(0, weight=0)
        self.feeds_frame.grid_rowconfigure(1, weight=1)
        self.feeds_frame.grid_columnconfigure(0, weight=1)
        self.feeds_frame.grid_columnconfigure(1, weight=1)

        # Camera feed header + container
        self.cam_header = ctk.CTkLabel(
            self.feeds_frame, text="📷  Live Camera Feed",
            font=ctk.CTkFont(size=14, weight="bold"), text_color="#90CAF9"
        )
        self.cam_header.grid(row=0, column=0, padx=10, pady=(8, 2), sticky="w")

        self.cam_container = ctk.CTkFrame(self.feeds_frame, corner_radius=10, fg_color="#1a1a1a")
        self.cam_container.grid(row=1, column=0, sticky="nsew", padx=(10, 5), pady=(2, 10))
        self.cam_container.grid_rowconfigure(0, weight=1)
        self.cam_container.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(
            self.cam_container, text="Awaiting camera feed…",
            font=ctk.CTkFont(size=16, weight="bold"), text_color="#555555"
        )
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)

        # Depth map header + container
        self.depth_header = ctk.CTkLabel(
            self.feeds_frame, text="🌊  Depth Map",
            font=ctk.CTkFont(size=14, weight="bold"), text_color="#CE93D8"
        )
        self.depth_header.grid(row=0, column=1, padx=10, pady=(8, 2), sticky="w")

        self.depth_container = ctk.CTkFrame(self.feeds_frame, corner_radius=10, fg_color="#1a1a1a")
        self.depth_container.grid(row=1, column=1, sticky="nsew", padx=(5, 10), pady=(2, 10))
        self.depth_container.grid_rowconfigure(0, weight=1)
        self.depth_container.grid_columnconfigure(0, weight=1)

        self.depth_label = ctk.CTkLabel(
            self.depth_container, text="Depth data will appear here…",
            font=ctk.CTkFont(size=16, weight="bold"), text_color="#555555"
        )
        self.depth_label.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)

        # ─── Bottom Info Panel ──────────────────────────────
        self.info_panel = ctk.CTkFrame(self.main_frame, height=110, corner_radius=10, fg_color="#333333")
        self.info_panel.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10))
        self.info_panel.grid_columnconfigure(1, weight=1)

        self.stat_label_desc = ctk.CTkLabel(
            self.info_panel, text="Recent Alerts:",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        self.stat_label_desc.grid(row=0, column=0, padx=20, pady=(12, 4), sticky="nw")

        self.detection_label = ctk.CTkLabel(
            self.info_panel, text="No immediate hazards detected.",
            font=ctk.CTkFont(size=15), text_color="#A5D6A7",
            justify="left", wraplength=700
        )
        self.detection_label.grid(row=0, column=1, padx=20, pady=(12, 4), sticky="w")

        self.stats_dist = ctk.CTkLabel(
            self.info_panel, text="Nearest Object: N/A",
            font=ctk.CTkFont(size=13)
        )
        self.stats_dist.grid(row=1, column=0, columnspan=2, padx=20, pady=(2, 12), sticky="w")

        # ─── Colormap LUT for fast depth visualization ──────
        # Pre-build a 256-entry BGR lookup table so we never
        # call the slow matplotlib cmap() per-pixel at runtime.
        cmap = matplotlib.colormaps.get_cmap("Spectral_r")
        lut_rgb = (cmap(np.arange(256))[:, :3] * 255).astype(np.uint8)  # (256, 3) RGB
        self.depth_lut = lut_rgb[:, ::-1]  # convert to BGR for cv2  (256, 3)

        # ─── Depth render cache ─────────────────────────────
        self._cached_depth_id = None      # id() of the last rendered depth array
        self._cached_depth_image = None   # pre-rendered BGR image

        # ─── State ──────────────────────────────────────────
        self.visual_aid = None
        self.cap = None
        self.is_running = False
        self.update_loop_id = None

        self.start_btn.configure(state="disabled")
        threading.Thread(target=self.init_ai, daemon=True).start()

    # ────────────────────────────────────────────────────────
    #  AI Initialization
    # ────────────────────────────────────────────────────────
    def init_ai(self):
        try:
            self.visual_aid = OptimizedVisualAid()
            self.status_label.configure(
                text="✅ Models loaded — ready to start",
                text_color="#4CAF50"
            )
            self.start_btn.configure(state="normal")
        except Exception as e:
            self.status_label.configure(
                text="❌ Model initialization failed",
                text_color="#F44336"
            )
            print("AI Load Error:", e)

    # ────────────────────────────────────────────────────────
    #  Camera Start / Stop
    # ────────────────────────────────────────────────────────
    def start_camera(self):
        if not self.is_running and self.visual_aid is not None:
            # Try camera indices 0-4 to find an available device
            self.cap = None
            for idx in range(5):
                test_cap = cv2.VideoCapture(idx)
                if test_cap.isOpened():
                    self.cap = test_cap
                    print(f"Camera found at index {idx}")
                    break
                test_cap.release()

            if self.cap is None or not self.cap.isOpened():
                self.detection_label.configure(
                    text="Error: No camera device found (tried indices 0–4).",
                    text_color="#F44336"
                )
                return

            # Set camera resolution to 1280x720 (16:9)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            self.is_running = True
            self.status_label.configure(text="🔴 Live — Capturing", text_color="#4CAF50")
            self.start_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal")
            self.video_label.configure(text="")
            self.depth_label.configure(text="")
            self.update_frame()

    def stop_camera(self):
        self.is_running = False
        if self.cap:
            self.cap.release()

        if self.update_loop_id:
            self.after_cancel(self.update_loop_id)
            self.update_loop_id = None

        self.video_label.configure(image=None, text="Camera Offline")
        self.depth_label.configure(image=None, text="No depth data")
        self.status_label.configure(text="System: Idle", text_color="#FFC107")
        self.start_btn.configure(state="normal")
        self.detection_label.configure(text="No active detection.", text_color="grey")
        self.stats_dist.configure(text="Nearest Object: N/A")

    # ────────────────────────────────────────────────────────
    #  Render depth map with closest/farthest annotations
    # ────────────────────────────────────────────────────────
    def render_depth_map(self, depth_raw):
        """
        Convert raw depth (float H×W) into a colorized BGR image
        with closest / farthest point markers and text.
        Uses a pre-built LUT for speed instead of matplotlib per-pixel.
        """
        min_val = depth_raw.min()
        max_val = depth_raw.max()

        min_loc = np.unravel_index(np.argmin(depth_raw), depth_raw.shape)
        max_loc = np.unravel_index(np.argmax(depth_raw), depth_raw.shape)

        # Normalize to 0-255
        drange = max_val - min_val
        if drange < 1e-6:
            normed = np.zeros_like(depth_raw, dtype=np.uint8)
        else:
            normed = ((depth_raw - min_val) / drange * 255.0).astype(np.uint8)

        # Fast LUT-based colormap (single numpy index op)
        colored = self.depth_lut[normed]  # (H, W, 3) BGR
        colored = np.ascontiguousarray(colored)  # needed for cv2 drawing

        # --- Annotate closest point (green circle + label) ---
        # In Depth Anything, higher values = closer, so max_loc = closest
        cv2.circle(colored, (max_loc[1], max_loc[0]), 8, (0, 255, 0), -1)
        cv2.circle(colored, (max_loc[1], max_loc[0]), 10, (255, 255, 255), 2)
        cv2.putText(
            colored, "Closest",
            (max_loc[1] + 14, max_loc[0] + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA
        )

        # --- Annotate farthest point (magenta circle + label) ---
        cv2.circle(colored, (min_loc[1], min_loc[0]), 8, (255, 0, 255), -1)
        cv2.circle(colored, (min_loc[1], min_loc[0]), 10, (255, 255, 255), 2)
        cv2.putText(
            colored, "Farthest",
            (min_loc[1] + 14, min_loc[0] + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA
        )

        # --- Legend overlay (top-left) ---
        cv2.putText(
            colored, f"Closest:  {max_val:.1f}",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA
        )
        cv2.putText(
            colored, f"Farthest: {min_val:.1f}",
            (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2, cv2.LINE_AA
        )

        return colored

    # ────────────────────────────────────────────────────────
    #  Main update loop
    # ────────────────────────────────────────────────────────
    def update_frame(self):
        if not self.is_running:
            return

        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # ── Push frame to AI pipeline ──────────────
                self.visual_aid.frame_count += 1
                if self.visual_aid.frame_count % self.visual_aid.process_every_n_frames == 0:
                    if not self.visual_aid.frame_queue.full():
                        self.visual_aid.frame_queue.put_nowait(frame.copy())

                try:
                    self.visual_aid.last_results = self.visual_aid.result_queue.get_nowait()
                except queue.Empty:
                    pass

                # ── TTS ────────────────────────────────────
                if self.tts_var.get():
                    if self.visual_aid.last_results:
                        texts = [d["text"] for d in self.visual_aid.last_results[:2]]
                        self.visual_aid.latest_announce_text = ". ".join(texts)
                    else:
                        self.visual_aid.latest_announce_text = "Path clear"

                    now = time.time()
                    if now - self.visual_aid.last_announce_time > self.visual_aid.announce_interval_s:
                        self.visual_aid.last_announce_time = now
                        self.visual_aid.speak(self.visual_aid.latest_announce_text, force=True)

                # ── Draw detections on camera frame ────────
                display = frame.copy()
                fh, fw = display.shape[:2]  # frame height, frame width
                closest_dist = 999
                has_warning = False

                for d in self.visual_aid.last_results:
                    x1, y1, x2, y2 = d["bbox"]
                    # Clamp bounding box coordinates to frame boundaries
                    x1 = max(0, min(x1, fw - 1))
                    y1 = max(0, min(y1, fh - 1))
                    x2 = max(0, min(x2, fw - 1))
                    y2 = max(0, min(y2, fh - 1))
                    color = (0, 0, 255) if d["warning"] else (0, 255, 0)
                    if d["warning"]:
                        has_warning = True

                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                    # Background bar for readable text
                    text_w = len(d["text"]) * 7
                    cv2.rectangle(display, (x1, max(0, y1 - 22)), (min(x1 + text_w, fw - 1), y1), color, -1)
                    cv2.putText(
                        display, d["text"],
                        (x1 + 3, max(12, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA
                    )

                    # Parse distance for stats panel
                    try:
                        dist_str = d["text"].split()[-2]
                        dist = float(dist_str)
                        if dist < closest_dist:
                            closest_dist = dist
                    except Exception:
                        pass

                # ── Update info panel ──────────────────────
                if self.visual_aid.last_results:
                    self.detection_label.configure(
                        text=f"Detected: {self.visual_aid.last_results[0]['text']}",
                        text_color="#ef5350" if has_warning else "#A5D6A7"
                    )
                    if closest_dist != 999:
                        self.stats_dist.configure(text=f"Nearest Object: ~{closest_dist:.2f} meters")
                else:
                    self.detection_label.configure(
                        text="Path clear. No immediate hazards detected.",
                        text_color="#A5D6A7"
                    )
                    self.stats_dist.configure(text="Nearest Object: N/A")

                # ── Compute container sizes (preserve aspect ratio) ──
                half_w = max(300, (self.feeds_frame.winfo_width() // 2) - 20)
                feed_h = max(250, self.cam_container.winfo_height() - 6)

                # Compute display size that fits inside (half_w, feed_h)
                # while preserving the source frame's aspect ratio.
                src_h, src_w = display.shape[:2]
                src_aspect = src_w / src_h  # e.g. 16/9 ≈ 1.778
                container_aspect = half_w / feed_h

                if src_aspect > container_aspect:
                    # frame is wider than container → fit to width
                    disp_w = half_w
                    disp_h = int(half_w / src_aspect)
                else:
                    # frame is taller than container → fit to height
                    disp_h = feed_h
                    disp_w = int(feed_h * src_aspect)

                # ── Camera feed → CTkImage ─────────────────
                rgb_cam = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                pil_cam = Image.fromarray(rgb_cam)
                ctk_cam = ctk.CTkImage(light_image=pil_cam, dark_image=pil_cam, size=(disp_w, disp_h))
                self.video_label.configure(image=ctk_cam)

                # ── Depth map → CTkImage (cached) ─────────
                depth_ref = self.visual_aid.last_depth
                if depth_ref is not None:
                    depth_id = id(depth_ref)
                    # Only re-render when the AI thread produced a new depth array
                    if depth_id != self._cached_depth_id:
                        self._cached_depth_id = depth_id
                        self._cached_depth_image = self.render_depth_map(depth_ref)

                    if self._cached_depth_image is not None:
                        rgb_depth = cv2.cvtColor(self._cached_depth_image, cv2.COLOR_BGR2RGB)
                        pil_depth = Image.fromarray(rgb_depth)
                        ctk_depth = ctk.CTkImage(light_image=pil_depth, dark_image=pil_depth, size=(disp_w, disp_h))
                        self.depth_label.configure(image=ctk_depth)

        self.update_loop_id = self.after(30, self.update_frame)  # ~30 fps

    # ────────────────────────────────────────────────────────
    def protocol_on_close(self):
        self.stop_camera()
        self.destroy()


if __name__ == "__main__":
    app = App()
    app.protocol("WM_DELETE_WINDOW", app.protocol_on_close)
    app.mainloop()