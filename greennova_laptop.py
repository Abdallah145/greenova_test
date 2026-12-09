"""GreenNova Smart Sorting: responsive live camera + independent AI and USB workers.

Preview: python greennova_laptop.py
ESP32:   python greennova_laptop.py --port COM4
DONE:    python greennova_laptop.py --port COM4 --require-done
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import os
import re
import threading
import time

# Set before TensorFlow is imported by the inference worker.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
from esp32_serial import CONFIDENCE_THRESHOLD, ESP32Link, SortCycle

BASE = Path(__file__).resolve().parent
EXPECTED = {"Plastic", "Metal", "Paper", "Other", "No_Item"}
MATERIALS = ("Plastic", "Metal", "Paper", "Other", "No_Item")
CANONICAL = {"plastic": "Plastic", "metal": "Metal", "paper": "Paper", "other": "Other",
             "no item": "No_Item", "noitem": "No_Item"}
MAX_AGE = 1.5  # seconds: never actuate based on stale camera/inference output
WINDOW = "GreenNova AI - Camera Test"


@dataclass(frozen=True)
class Frame:
    number: int
    captured: float
    image: np.ndarray
    fps: float


@dataclass(frozen=True)
class Prediction:
    frame_number: int
    captured: float
    finished: float
    label: str
    confidence: float
    scores: tuple
    milliseconds: float
    fps: float


class Shared:
    """Latest frame/result only. No growing queue; never hold lock during I/O or inference."""
    def __init__(self):
        self.lock = threading.Lock()
        self.data = dict(frame=None, prediction=None, camera_status="Starting camera...",
                         model_status="Loading model...", camera_error="", model_error="",
                         serial_state="CONNECTING", serial_status="Opening USB port...")

    def put(self, **values):
        with self.lock:
            self.data.update(values)

    def snapshot(self):
        with self.lock:
            return self.data.copy()


def read_labels(path):
    labels = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        label = re.sub(r"^\s*\d+\s+", "", line.strip())
        if label:
            key = re.sub(r"[_\s-]+", " ", label.casefold()).strip()
            labels.append(CANONICAL.get(key, label))
    if len(labels) != 5 or set(labels) != EXPECTED:
        raise ValueError(f"Unexpected labels: {labels}. Use all five expected classes.")
    return labels


def open_capture(args):
    available = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "default": cv2.CAP_ANY}
    choices = (["dshow", "msmf", "default"] if os.name == "nt" else ["default"]) if args.backend == "auto" else [args.backend]
    for name in choices:
        cap = cv2.VideoCapture(args.camera, available[name])
        if cap.isOpened():
            # Requested settings, not guaranteed by camera drivers.
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            cap.set(cv2.CAP_PROP_FPS, args.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, first = cap.read()
            if ok and first is not None and first.size:
                print(f"Camera ready: {name}, {first.shape[1]}x{first.shape[0]}", flush=True)
                return cap, first
        cap.release()
    raise RuntimeError("Cannot open camera. Close browser/Teams/Camera or try --camera 1 --backend msmf.")


def camera_worker(shared, stop, args, opener=open_capture):
    cap = None
    try:
        cap, image = opener(args)
        number, last, fps, failures = 0, None, 0.0, 0
        while not stop.is_set():
            now = time.monotonic()
            number += 1
            if last is not None and now > last:
                instant = 1.0 / (now - last)
                fps = instant if not fps else 0.9 * fps + 0.1 * instant
            last = now
            # Never draw into the shared image; OpenCV returns a new frame per read.
            shared.put(frame=Frame(number, now, image, fps), camera_status="Live camera")
            while not stop.is_set():
                ok, image = cap.read()
                if ok and image is not None and image.size:
                    failures = 0
                    break
                failures += 1
                if failures >= 8:
                    raise RuntimeError("Camera stopped providing frames. Check the camera connection.")
                stop.wait(0.04)
    except Exception as exc:
        shared.put(camera_error=str(exc), camera_status="Camera unavailable")
        print("CAMERA ERROR:", exc, flush=True)
    finally:
        if cap is not None:
            cap.release()


def preprocess(image):
    h, w = image.shape[:2]
    side = min(h, w)
    x, y = (w - side) // 2, (h - side) // 2
    crop = image[y:y + side, x:x + side]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    return np.expand_dims(rgb.astype(np.float32) / 127.5 - 1.0, 0)


def load_predictor(args, labels):
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(args.threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    model = tf.keras.models.load_model(str(BASE / "keras_model.h5"), compile=False)
    if tuple(model.input_shape[1:]) != (224, 224, 3):
        raise ValueError(f"Unexpected model input: {model.input_shape}")
    if model.output_shape[-1] != len(labels):
        raise ValueError("Model output and labels.txt do not match.")
    dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
    def eager(data):
        return np.asarray(model(data, training=False))
    if not args.eager:
        try:
            @tf.function(input_signature=[tf.TensorSpec((1, 224, 224, 3), tf.float32)], autograph=False)
            def graph(data):
                return model(data, training=False)
            def predict(data):
                return np.asarray(graph(data))
            predict(dummy)  # Trace and warm up once, outside live display loop.
            predict(dummy)
            print("AI engine: TensorFlow graph inference", flush=True)
            return predict
        except Exception as exc:
            print("Graph warm-up failed; using compatible eager inference:", exc, flush=True)
    eager(dummy)
    print("AI engine: eager inference", flush=True)
    return eager


def inference_worker(shared, stop, args, labels, factory=load_predictor):
    try:
        predict = factory(args, labels)
        shared.put(model_status="Model ready")
        print("Model ready. Class order:", labels, flush=True)
        last_number, last_finish, fps, next_start = -1, None, 0.0, 0.0
        while not stop.is_set():
            snap = shared.snapshot()
            sample = snap["frame"]
            now = time.monotonic()
            if snap["camera_error"]:
                return
            if sample is None or sample.number == last_number or now < next_start:
                stop.wait(0.005)
                continue
            if now - sample.captured > MAX_AGE:
                stop.wait(0.02)
                continue
            last_number = sample.number
            start = time.monotonic()
            next_start = start + 1.0 / args.ai_fps
            raw = np.asarray(predict(preprocess(sample.image)))
            finish = time.monotonic()
            if raw.shape != (1, len(labels)):
                raise ValueError(f"Unexpected prediction shape {raw.shape}")
            scores = raw[0]
            valid = np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1.000001).all()
            if valid:
                index = int(np.argmax(scores))
                label, confidence = labels[index], min(1.0, float(scores[index]))
                values = tuple(float(np.clip(v, 0, 1)) for v in scores)
            else:
                label, confidence, values = "Invalid prediction", 0.0, tuple(0.0 for _ in labels)
            if last_finish is not None and finish > last_finish:
                instant = 1.0 / (finish - last_finish)
                fps = instant if not fps else 0.8 * fps + 0.2 * instant
            last_finish = finish
            shared.put(prediction=Prediction(sample.number, sample.captured, finish, label,
                       confidence, values, (finish - start) * 1000, fps))
    except Exception as exc:
        shared.put(model_error=str(exc), model_status="Model unavailable")
        print("MODEL ERROR:", exc, flush=True)


def is_fresh(snapshot, now):
    frame, pred = snapshot["frame"], snapshot["prediction"]
    return (not snapshot["camera_error"] and not snapshot["model_error"] and
            frame is not None and pred is not None and
            0 <= now - frame.captured <= MAX_AGE and 0 <= now - pred.captured <= MAX_AGE)


def serial_worker(shared, stop, args, factory=ESP32Link):
    link = cycle = None
    try:
        link = factory(args.port)
        cycle = SortCycle(link.send, require_done=args.require_done)
        last_number = -1
        shared.put(serial_state=cycle.state, serial_status=cycle.status)
        print("REPEAT MODE: same item can trigger again after each cycle. Keep hands clear.", flush=True)
        if not args.require_done:
            print("LEGACY: ACCEPTED + 6s timer, no physical door confirmation.", flush=True)
        while not stop.is_set():
            now = time.monotonic()
            for response in link.poll():
                cycle.receive(response, now)
            cycle.tick(now)
            snap = shared.snapshot()
            now = time.monotonic()
            pred = snap["prediction"]
            if snap["camera_error"] or snap["model_error"]:
                if cycle.state != "FAULT":
                    cycle.fault("Camera or AI stopped; no further commands")
            elif not is_fresh(snap, now):
                # Reset accumulated stability, but continue polling outstanding cycles.
                if cycle.state == "READY":
                    cycle.observe("Invalid prediction", 0.0, now)
                    cycle.status = "Ready | waiting for fresh AI"
                if pred is not None:
                    last_number = max(last_number, pred.frame_number)
            elif pred.frame_number > last_number:
                # Count only NEW predictions, never display refreshes or duplicate frames.
                last_number = pred.frame_number
                if not stop.is_set():
                    cycle.observe(pred.label, pred.confidence, now)
            shared.put(serial_state=cycle.state, serial_status=cycle.status)
            stop.wait(0.015)
    except Exception as exc:
        if cycle is not None:
            cycle.fault(f"USB error: {exc}")
        shared.put(serial_state="FAULT", serial_status=f"USB error: {exc}")
        print("USB ERROR:", exc, flush=True)
    finally:
        if cycle and cycle.state in {"WAIT_ACK", "SORTING", "CLOSING", "FAULT"}:
            print("Inspect hardware and confirm receiver idle before restarting.", flush=True)
        if link is not None:
            link.close()


# Original compact camera UI, with independent capture and inference.
W, H = 640, 480


def dashboard(snap, labels, args, now, display_fps):
    frame = snap["frame"]
    canvas = frame.image.copy() if frame is not None else np.zeros((H, W, 3), np.uint8)
    h, w = canvas.shape[:2]
    side = min(w, h)
    x, y = (w-side)//2, (h-side)//2
    cv2.rectangle(canvas, (x,y), (x+side-1,y+side-1), (100,210,120), 2)
    pred = snap["prediction"] if is_fresh(snap, now) else None
    valid = bool(pred and pred.label in MATERIALS[:-1] and pred.confidence >= CONFIDENCE_THRESHOLD)
    ink = (70,220,90) if valid else (0,190,255)
    if args.port:
        status = snap["serial_status"]
        if snap["serial_state"] == "FAULT":
            ink = (60,60,255)
    else:
        status = "PREVIEW ONLY | valid item" if valid else "PREVIEW ONLY | no action"
    if snap["model_error"] or snap["camera_error"]:
        status = "ERROR | see terminal"
        ink = (60,60,255)
    elif not pred:
        status = status.split(" | ")[0] + " | waiting for fresh AI"
    head = f"{pred.label}: {pred.confidence:.1%} | threshold 80%" if pred else "Waiting for AI | threshold 80%"
    first, _, second = status.partition(" | ")
    cv2.rectangle(canvas,(0,0),(w-1,min(h-1,91)),(24,24,24),-1)
    def line(text, yy, size, color, thickness=1):
        text = str(text).encode("ascii", "replace").decode("ascii")
        while text and cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,size,thickness)[0][0] > w-20:
            text = text[:-1]
        cv2.putText(canvas,text,(10,yy),cv2.FONT_HERSHEY_SIMPLEX,size,color,thickness,cv2.LINE_AA)
    line(head,27,.65,ink,2)
    line(first,54,.55,ink)
    line(second or "Q: exit",79,.49,(220,220,220))
    return canvas


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", help="Actual ESP32 USB port, e.g. COM4. Omit for preview.")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--require-done", action="store_true", help="Require receiver DONE after software closing command.")
    p.add_argument("--backend", choices=("auto","dshow","msmf","default"), default="auto")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30, help="Requested camera FPS (hardware dependent).")
    p.add_argument("--ai-fps", type=float, default=12, help="Maximum inference rate, independent of display FPS.")
    p.add_argument("--threads", type=int, default=min(4,max(1,(os.cpu_count() or 4)-2)))
    p.add_argument("--eager", action="store_true", help="Compatibility mode: skip TensorFlow graph optimization.")
    args = p.parse_args(argv)
    if args.require_done and not args.port:
        p.error("--require-done requires --port")
    # New firmware requires receiver DONE; never guess completion from a timer.
    args.require_done = bool(args.port)
    if not (1 <= args.fps <= 60 and 1 <= args.ai_fps <= 60 and 1 <= args.threads <= 32 and
            160 <= args.width <= 1920 and 120 <= args.height <= 1080 and args.camera >= 0):
        p.error("Invalid FPS, camera size/index or thread count.")
    return args


def main():
    args = parse_args()
    window = "GreenNova AI - ESP32" if args.port else WINDOW
    if not (BASE / "keras_model.h5").is_file():
        raise FileNotFoundError("Place keras_model.h5 next to this script.")
    labels = read_labels(BASE / "labels.txt")
    cv2.setNumThreads(1)
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD:.0%} | camera target: {args.fps} FPS | AI cap: {args.ai_fps:g}/s", flush=True)
    if not args.port:
        print("PREVIEW ONLY: no serial commands are sent.", flush=True)
    print("Press Q or Esc in the camera window to exit.", flush=True)
    shared, stop = Shared(), threading.Event()
    workers = [threading.Thread(target=camera_worker,args=(shared,stop,args),daemon=True,name="camera"),
               threading.Thread(target=inference_worker,args=(shared,stop,args,labels),daemon=True,name="inference")]
    if args.port:
        workers.append(threading.Thread(target=serial_worker,args=(shared,stop,args),daemon=True,name="usb"))
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window, W, H)
        for thread in workers:
            thread.start()
        last_frame, last_shown, display_fps = -1, None, 0.0
        while not stop.is_set():
            start = time.monotonic()
            snap = shared.snapshot()
            frame = snap["frame"]
            if frame is not None and frame.number != last_frame:
                if last_shown is not None and start > last_shown:
                    instant = 1 / (start - last_shown)
                    display_fps = instant if not display_fps else .9*display_fps+.1*instant
                last_frame, last_shown = frame.number, start
            if last_shown is not None and start-last_shown > MAX_AGE:
                display_fps = 0.0
            cv2.imshow(window, dashboard(snap,labels,args,time.monotonic(),display_fps))
            delay = max(1, int(1000 * (1/30 - (time.monotonic()-start))))
            if cv2.waitKey(delay) & 0xFF in (ord("q"),ord("Q"),27):
                break
            try:
                if cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                    break
            except cv2.error:
                break
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        cv2.destroyAllWindows()
        for thread in workers:
            if thread.ident is not None:
                thread.join(timeout=3.5 if thread.name=="usb" else 1.5)
        print("GreenNova stopped. No new commands will be sent.", flush=True)


if __name__ == "__main__":
    main()
