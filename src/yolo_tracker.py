#!/usr/bin/env python3
"""
yolo_tracker.py - Śledzenie osób z YOLO11n + BuWizz 3
Działa na Windows (OpenVINO) i macOS/Linux (Core ML / pt).
Architektura: YOLO w osobnym wątku → główna pętla ~30 fps.
Tryb symulacji: jeśli BuWizz nie znaleziony, działa bez niego.

Kamera jest fizycznie zamontowana na silniku PAN (obrócona o 90°).
Rotacja klatki = stała korekcja montażu (nie zależy od enkodera).
Sterowanie: czyste velocity control – silnik kręci się aż osoba jest na środku.
Stall detection: jeśli silnik dostaje moc ale się nie kręci → auto-boost.

STEROWANIE:
  [+] / [-]  - korekta montażu ±5°
  [r]        - zeruj korektę montażu
  [ESC]      - wyjście
"""

import asyncio
import threading
import time
import cv2
import sys
import numpy as np
import platform
import os
import logging
import glob

# ========== LOGGING ==========
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ========== SYSTEM ==========
SYSTEM = platform.system()

# ========== KONFIGURACJA ==========
SPEED        = 0.55      # maks prędkość silnika [-1, 1]
MIN_VELOCITY = 0.10      # martwa strefa – poniżej tej wartości = 0
DEADZONE_PX  = 8         # pikselowa martwa strefa wokół środka
CENTERED_ZONE_MULT = 2.5 # mnożnik deadzone dla trybu "CENTERED"

KP_PAN  = 0.60           # proporcjonalne wzmocnienie pan
KD_PAN  = 0.25           # pochodne wzmocnienie pan (tłumienie drgań)
KP_TILT = 0.0            # ustaw > 0 jeśli masz oś tilt
KD_TILT = 0.0

INVERT_PAN  = True
INVERT_TILT = True

# ── Stall detection ────────────────────────────────────────────────────────
STALL_TRIGGER_V      = 0.12
STALL_ENC_THRESHOLD  = 1.5
STALL_WINDOW_S       = 0.4
STALL_BOOST_STEP     = 0.05
STALL_BOOST_MAX      = 1.0
# ──────────────────────────────────────────────────────────────────────────

# Kamera
CAM_WIDTH   = 640
CAM_HEIGHT  = 480
CAM_FPS     = 30
CAM_BACKEND = cv2.CAP_DSHOW if SYSTEM == "Windows" else cv2.CAP_ANY

# Korekcja montażu kamery
MOUNT_ROTATION_DEG = 90.0

# ── OpenVINO / YOLO ────────────────────────────────────────────────────────
# "GPU"  = Intel iGPU (zalecane jeśli masz Intel Iris Xe / UHD)
# "CPU"  = fallback
# "AUTO" = OpenVINO sam wybiera najlepsze urządzenie
OV_DEVICE      = "GPU"       # <-- tu zmieniasz urządzenie
CONF_THRESHOLD = 0.45
YOLO_IMGSZ     = 320         # rozmiar wejścia modelu (320 lub 640)
PERSON_CLASS   = 0           # indeks klasy "person" w COCO

if SYSTEM == "Windows":
    OV_MODEL_DIR = "yolo11n_openvino_model"
else:
    OV_MODEL_DIR = "yolo11n_openvino_model"  # możesz zmienić na CoreML jeśli chcesz

LOOP_PERIOD = 1.0 / 30
# ==================================

# ── OpenVINO import ────────────────────────────────────────────────────────
try:
    from openvino import Core as OVCore
    OV_AVAILABLE = True
    logger.info("OpenVINO dostepne")
except ImportError:
    OV_AVAILABLE = False
    logger.error("Brak openvino. pip install openvino")
    sys.exit(1)

# Ultralytics tylko jako fallback (nie używamy do inferencji)
try:
    import lego_controller as lc
    LEGO_AVAILABLE = True
except ImportError:
    LEGO_AVAILABLE = False
    logger.warning("lego_controller niedostepny – tryb symulacji")

# ============================================================================
# PORTY
# ============================================================================
if LEGO_AVAILABLE:
    PORT_PAN  = lc.Buwizz_3_Ports.PORT_1
    PORT_TILT = lc.Buwizz_3_Ports.PORT_4
    _PAN_IDX  = int(lc.Buwizz_3_Ports.PORT_1)
    _TILT_IDX = int(lc.Buwizz_3_Ports.PORT_4)
else:
    PORT_PAN  = 0
    PORT_TILT = 3
    _PAN_IDX  = 0
    _TILT_IDX = 3

# ============================================================================
# ROTACJA KLATKI
# ============================================================================

def rotate_frame_fixed(frame: np.ndarray, mount_deg: float) -> np.ndarray:
    angle = mount_deg % 360.0
    if abs(angle) < 0.5:
        return frame
    h, w = frame.shape[:2]
    if abs(angle - 90) < 0.5:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif abs(angle - 180) < 0.5:
        return cv2.rotate(frame, cv2.ROTATE_180)
    elif abs(angle - 270) < 0.5:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -angle, 1.0)
    return cv2.warpAffine(frame, M, (w, h),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(0, 0, 0))


def _raw_to_signed(raw: int) -> int:
    if raw > 32767:
        return raw - 65536
    return raw

# ============================================================================
# WYBÓR KAMERY
# ============================================================================

def list_cameras(max_index: int = 8) -> list:
    found = []
    logger.info("Skanowanie kamer...")
    for i in range(max_index + 1):
        try:
            cap = cv2.VideoCapture(i, CAM_BACKEND)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                found.append(i)
                logger.info(f"  Kamera {i} dostepna")
        except Exception:
            pass
    return found


def choose_camera() -> int:
    found = list_cameras()
    if not found:
        logger.error("Brak kamer!")
        sys.exit(1)
    if len(found) == 1:
        logger.info(f"Auto-wybor kamery {found[0]}")
        return found[0]
    while True:
        try:
            c = int(input(f"Wybierz kamere {found}: ").strip())
            if c in found:
                return c
        except (ValueError, KeyboardInterrupt):
            sys.exit(0)

# ============================================================================
# WCZYTANIE MODELU OPENVINO
# ============================================================================

def load_ov_model(model_dir: str, device: str):
    """
    Wczytuje model OpenVINO z katalogu i kompiluje na wskazane urządzenie.
    Zwraca (compiled_model, input_layer, output_layer).
    """
    # Szukaj pliku .xml w katalogu modelu
    xml_files = glob.glob(os.path.join(model_dir, "*.xml"))
    if not xml_files:
        logger.error(f"Brak pliku .xml w {model_dir}")
        sys.exit(1)
    xml_path = xml_files[0]
    logger.info(f"Laduje OpenVINO model: {xml_path} → device={device}")

    core = OVCore()
    available = core.available_devices
    logger.info(f"Dostepne urzadzenia OpenVINO: {available}")

    # Jeśli żądane urządzenie niedostępne → fallback CPU
    if device not in available:
        logger.warning(f"Urzadzenie '{device}' niedostepne! Fallback → CPU")
        device = "CPU"

    model = core.read_model(xml_path)
    compiled = core.compile_model(model, device_name=device)

    infer_req = compiled.create_infer_request()
    input_layer  = compiled.input(0)
    output_layer = compiled.output(0)

    logger.info(f"Model skompilowany na: {device}")
    logger.info(f"  Input shape : {input_layer.shape}")
    logger.info(f"  Output shape: {output_layer.shape}")

    return compiled, infer_req, input_layer, output_layer

# ============================================================================
# PREPROCESSING I POSTPROCESSING YOLO
# ============================================================================

def preprocess_frame(frame: np.ndarray, imgsz: int) -> tuple:
    """
    Przygotowuje klatkę do inferencji YOLO.
    Zwraca (blob, scale_x, scale_y, pad_x, pad_y) – do odwrócenia koordynatów.
    Używa letterbox (zachowanie proporcji).
    """
    h, w = frame.shape[:2]

    # Letterbox
    scale = min(imgsz / w, imgsz / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x = (imgsz - new_w) // 2
    pad_y = (imgsz - new_h) // 2

    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    # BGR → RGB, HWC → CHW, normalizacja [0,1]
    blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    blob = np.expand_dims(blob, 0)  # [1, 3, H, W]

    return blob, scale, pad_x, pad_y


def postprocess_yolo(output: np.ndarray,
                     frame_w: int, frame_h: int,
                     scale: float, pad_x: int, pad_y: int,
                     conf_thresh: float) -> list:
    """
    Dekoduje wyjście YOLO11n OpenVINO.
    output shape: [1, 84, num_anchors]  (4 bbox + 80 klas)
    Zwraca listę dict: {xyxy, center, area}
    """
    # [1, 84, N] → [N, 84]
    preds = output[0].T  # [N, 84]

    boxes_xywh = preds[:, :4]    # cx, cy, w, h w pikselach modelu
    scores_all  = preds[:, 4:]   # [N, 80]

    # Tylko klasa "person" (indeks 0)
    person_scores = scores_all[:, PERSON_CLASS]
    mask = person_scores >= conf_thresh
    if not mask.any():
        return []

    boxes_xywh    = boxes_xywh[mask]
    person_scores = person_scores[mask]

    # cx,cy,w,h → x1,y1,x2,y2  (w przestrzeni modelu 320x320)
    cx, cy = boxes_xywh[:, 0], boxes_xywh[:, 1]
    bw, bh = boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1 = cx - bw / 2
    y1 = cy - bh / 2
    x2 = cx + bw / 2
    y2 = cy + bh / 2

    # Odwróć letterbox → oryginalne współrzędne ramki
    x1 = (x1 - pad_x) / scale
    y1 = (y1 - pad_y) / scale
    x2 = (x2 - pad_x) / scale
    y2 = (y2 - pad_y) / scale

    # Przytnij do rozmiaru ramki
    x1 = np.clip(x1, 0, frame_w)
    y1 = np.clip(y1, 0, frame_h)
    x2 = np.clip(x2, 0, frame_w)
    y2 = np.clip(y2, 0, frame_h)

    # NMS (OpenCV)
    boxes_for_nms = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
    scores_list   = person_scores.tolist()
    indices = cv2.dnn.NMSBoxes(boxes_for_nms, scores_list, conf_thresh, 0.45)

    dets = []
    if len(indices) > 0:
        for i in (indices.flatten() if hasattr(indices, 'flatten') else indices):
            ix1, iy1, ix2, iy2 = int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i])
            dets.append({
                "xyxy":   (ix1, iy1, ix2, iy2),
                "center": ((ix1 + ix2) / 2.0, (iy1 + iy2) / 2.0),
                "area":   (ix2 - ix1) * (iy2 - iy1),
                "conf":   float(person_scores[i]),
            })
    return dets

# ============================================================================
# WĄTEK YOLO (OpenVINO bezpośrednio)
# ============================================================================

class YoloWorker:
    def __init__(self, compiled_model, infer_req, input_layer, output_layer):
        self._compiled     = compiled_model
        self._infer_req    = infer_req
        self._input_layer  = input_layer
        self._output_layer = output_layer

        self._lock          = threading.Lock()
        self._latest_dets   = []
        self._pending_frame = None
        self._new_frame     = threading.Event()
        self._stop          = threading.Event()
        self._yolo_fps      = 0.0
        self._thread        = threading.Thread(target=self._run, daemon=True)

    def start(self):  self._thread.start()
    def stop(self):
        self._stop.set()
        self._new_frame.set()

    def submit_frame(self, frame: np.ndarray):
        with self._lock:
            self._pending_frame = frame.copy()
        self._new_frame.set()

    def get_latest(self) -> list:
        with self._lock:
            return list(self._latest_dets)

    def get_yolo_fps(self) -> float:
        with self._lock:
            return self._yolo_fps

    def _run(self):
        t_prev = time.time()
        while not self._stop.is_set():
            self._new_frame.wait(timeout=1.0)
            self._new_frame.clear()
            if self._stop.is_set():
                break
            with self._lock:
                frame = self._pending_frame
                self._pending_frame = None
            if frame is None:
                continue

            try:
                fh, fw = frame.shape[:2]
                blob, scale, pad_x, pad_y = preprocess_frame(frame, YOLO_IMGSZ)

                # Inferencja OpenVINO
                result = self._infer_req.infer({self._input_layer: blob})
                output = result[self._output_layer]  # [1, 84, N]

                dets = postprocess_yolo(
                    output, fw, fh, scale, pad_x, pad_y, CONF_THRESHOLD
                )

                now = time.time()
                with self._lock:
                    self._latest_dets = dets
                    self._yolo_fps    = 1.0 / max(1e-3, now - t_prev)
                t_prev = now

            except Exception as e:
                logger.warning(f"YOLO blad: {e}", exc_info=True)

# ============================================================================
# SYMULACJA
# ============================================================================

class _SimMotor:
    def __init__(self, pos: float):
        self.abs_position = int(pos)

class SimBuwizz:
    def __init__(self):
        self._pan = 0.0;  self._tilt = 0.0
        self._pv  = 0.0;  self._tv   = 0.0

    async def start(self): pass
    async def set_data_refresh_rate(self, _): pass
    async def set_powerup_motor_mode(self, *_): pass
    async def exit(self): pass

    async def get_status(self):
        self._pan  += self._pv * 4.0
        self._tilt += self._tv * 4.0
        return self

    @property
    def powerup_motor_statuses(self):
        return [
            _SimMotor(self._pan),
            _SimMotor(0.0),
            _SimMotor(0.0),
            _SimMotor(self._tilt),
        ]

    async def set_motor_velocity(self, port, v: float):
        p = int(port) if port is not None else -1
        if p == _PAN_IDX:    self._pv = v
        elif p == _TILT_IDX: self._tv = v

# ============================================================================
# ODCZYT ENKODERÓW
# ============================================================================

async def get_encoder_positions(buwizz, _sim_mode: bool) -> tuple:
    try:
        status = await buwizz.get_status()
        if status is None:
            return 0.0, 0.0
        motors   = status.powerup_motor_statuses
        pan_deg  = float(_raw_to_signed(int(motors[_PAN_IDX].abs_position)))
        tilt_deg = float(_raw_to_signed(int(motors[_TILT_IDX].abs_position)))
        return pan_deg, tilt_deg
    except Exception as e:
        logger.debug(f"Enkoder blad: {e}")
        return 0.0, 0.0

# ============================================================================
# STALL DETECTOR
# ============================================================================

class StallDetector:
    def __init__(self):
        self._boost_pan  = 0.0
        self._boost_tilt = 0.0
        self._last_pan   = 0.0
        self._last_tilt  = 0.0
        self._stall_start_pan  = None
        self._stall_start_tilt = None

    def update(self, cmd_pan: float, cmd_tilt: float,
               enc_pan: float, enc_tilt: float) -> tuple:
        now = time.time()

        pan_moving = abs(enc_pan - self._last_pan) >= STALL_ENC_THRESHOLD
        if abs(cmd_pan) >= STALL_TRIGGER_V and not pan_moving:
            if self._stall_start_pan is None:
                self._stall_start_pan = now
            elif now - self._stall_start_pan >= STALL_WINDOW_S:
                self._boost_pan = min(self._boost_pan + STALL_BOOST_STEP,
                                      STALL_BOOST_MAX - abs(cmd_pan))
                logger.debug(f"PAN STALL boost={self._boost_pan:.2f}")
        else:
            self._stall_start_pan = None
            self._boost_pan = 0.0

        tilt_moving = abs(enc_tilt - self._last_tilt) >= STALL_ENC_THRESHOLD
        if abs(cmd_tilt) >= STALL_TRIGGER_V and not tilt_moving:
            if self._stall_start_tilt is None:
                self._stall_start_tilt = now
            elif now - self._stall_start_tilt >= STALL_WINDOW_S:
                self._boost_tilt = min(self._boost_tilt + STALL_BOOST_STEP,
                                       STALL_BOOST_MAX - abs(cmd_tilt))
                logger.debug(f"TILT STALL boost={self._boost_tilt:.2f}")
        else:
            self._stall_start_tilt = None
            self._boost_tilt = 0.0

        self._last_pan  = enc_pan
        self._last_tilt = enc_tilt

        out_pan  = cmd_pan  + np.sign(cmd_pan)  * self._boost_pan
        out_tilt = cmd_tilt + np.sign(cmd_tilt) * self._boost_tilt

        return (float(np.clip(out_pan, -1.0, 1.0)),
                float(np.clip(out_tilt, -1.0, 1.0)),
                self._boost_pan > 0 or self._boost_tilt > 0)

# ============================================================================
# TRACKER OSOBY
# ============================================================================

class PersonTracker:
    def __init__(self):
        self._t_prev        = time.time()
        self._pan_err_prev  = 0.0
        self._tilt_err_prev = 0.0
        self.frame_w        = CAM_WIDTH
        self.frame_h        = CAM_HEIGHT

    def is_centered(self, target: dict) -> bool:
        tx, ty = target["center"]
        nx = abs(tx - self.frame_w / 2.0) / (self.frame_w / 2.0)
        ny = abs(ty - self.frame_h / 2.0) / (self.frame_h / 2.0)
        zone = (DEADZONE_PX * CENTERED_ZONE_MULT) / (self.frame_w / 2.0)
        return nx < zone and ny < zone

    def compute_velocity(self, target) -> tuple:
        now = time.time()
        dt  = max(1e-3, now - self._t_prev)
        self._t_prev = now

        if target is None:
            self._pan_err_prev  = 0.0
            self._tilt_err_prev = 0.0
            return 0.0, 0.0

        if self.is_centered(target):
            self._pan_err_prev  = 0.0
            self._tilt_err_prev = 0.0
            return 0.0, 0.0

        tx, ty = target["center"]
        half_w = self.frame_w / 2.0
        half_h = self.frame_h / 2.0

        err_pan  = (tx - half_w) / half_w
        err_tilt = (ty - half_h) / half_h

        dpz_pan  = DEADZONE_PX / half_w
        dpz_tilt = DEADZONE_PX / half_h
        if abs(err_pan)  < dpz_pan:  err_pan  = 0.0
        if abs(err_tilt) < dpz_tilt: err_tilt = 0.0

        d_pan  = (err_pan  - self._pan_err_prev)  / dt
        d_tilt = (err_tilt - self._tilt_err_prev) / dt
        self._pan_err_prev  = err_pan
        self._tilt_err_prev = err_tilt

        pv = float(np.clip(KP_PAN  * err_pan  + KD_PAN  * d_pan,  -SPEED, SPEED))
        tv = float(np.clip(KP_TILT * err_tilt + KD_TILT * d_tilt, -SPEED, SPEED))
        return pv, tv

    @staticmethod
    def apply_dead_zone(v: float) -> float:
        return v if abs(v) >= MIN_VELOCITY else 0.0

# ============================================================================
# GŁÓWNA PĘTLA
# ============================================================================

async def main():
    buwizz     = None
    cap        = None
    yolo_w     = None
    sim_mode   = False
    mount_deg  = MOUNT_ROTATION_DEG

    try:
        # 1. BuWizz
        if LEGO_AVAILABLE:
            logger.info("Szukam BuWizz...")
            try:
                async for device in lc.scan():
                    buwizz = device
                    break
            except Exception as e:
                logger.warning(f"Blad skanowania: {e}")

        if buwizz is None:
            logger.warning("BuWizz nie znaleziony – SYMULACJA")
            buwizz   = SimBuwizz()
            sim_mode = True

        await buwizz.start()
        await buwizz.set_data_refresh_rate(100)
        if not sim_mode and LEGO_AVAILABLE:
            await buwizz.set_powerup_motor_mode(PORT_PAN,  lc.Buwizz_3_PU_Modes.DEFAULT)
            await buwizz.set_powerup_motor_mode(PORT_TILT, lc.Buwizz_3_PU_Modes.DEFAULT)
        logger.info(f"BuWizz {'polaczony' if not sim_mode else '(symulacja)'}")

        # 2. Kamera
        cam_index = choose_camera()
        cap = cv2.VideoCapture(cam_index, CAM_BACKEND)
        if not cap.isOpened():
            logger.error("Nie mozna otworzyc kamery!")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS,          CAM_FPS)
        logger.info(f"Kamera {cam_index} ({CAM_WIDTH}x{CAM_HEIGHT})")

        # 3. OpenVINO model (bezpośrednio – bez Ultralytics!)
        compiled, infer_req, input_layer, output_layer = load_ov_model(
            OV_MODEL_DIR, OV_DEVICE
        )
        yolo_w = YoloWorker(compiled, infer_req, input_layer, output_layer)
        yolo_w.start()
        logger.info("Watek YOLO (OpenVINO) uruchomiony")

        # 4. Tracker + stall detector
        tracker = PersonTracker()
        stall   = StallDetector()

        cv2.namedWindow("Smart Tracker", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Smart Tracker", 800, 640)

        frame_count = 0
        fps_time    = time.time()
        fps_display = 0
        enc_pan = enc_tilt = 0.0

        logger.info("=" * 55)
        logger.info(f"YOLO Tracker [{'SYMULACJA' if sim_mode else 'BuWizz'}]")
        logger.info(f"OpenVINO device: {OV_DEVICE}  model: {OV_MODEL_DIR}")
        logger.info(f"Korekcja montazu: {mount_deg:.0f}deg  [+/-/r]")
        logger.info("[ESC] wyjscie")
        logger.info("=" * 55)

        while True:
            iter_start = time.time()

            enc_pan, enc_tilt = await get_encoder_positions(buwizz, sim_mode)

            ret, frame = cap.read()
            if not ret:
                logger.warning("Blad odczytu ramki")
                break

            frame = cv2.flip(frame, 1)
            frame = rotate_frame_fixed(frame, mount_deg)

            fh, fw = frame.shape[:2]
            tracker.frame_w = fw
            tracker.frame_h = fh
            frame_count += 1

            yolo_w.submit_frame(frame)

            now = time.time()
            if now - fps_time >= 1.0:
                fps_display = frame_count
                frame_count = 0
                fps_time    = now

            dets   = yolo_w.get_latest()
            target = (sorted(dets, key=lambda x: x["area"], reverse=True)[0]
                      if dets else None)

            pv_raw, tv_raw = tracker.compute_velocity(target)

            pv = tracker.apply_dead_zone(pv_raw)
            tv = tracker.apply_dead_zone(tv_raw)

            if INVERT_PAN:  pv = -pv
            if INVERT_TILT: tv = -tv

            pv, tv, is_stalled = stall.update(pv, tv, enc_pan, enc_tilt)

            try:
                await buwizz.set_motor_velocity(PORT_PAN,  pv)
                await buwizz.set_motor_velocity(PORT_TILT, tv)
            except Exception as e:
                logger.debug(f"Motor error: {e}")

            # ── HUD ──────────────────────────────────────────────────────────
            if target:
                centered = tracker.is_centered(target)
                mode  = "CENTERED" if centered else "TRACKING"
                color = (0, 255, 255) if centered else (0, 255, 0)
            else:
                mode  = "NO TARGET"
                color = (100, 100, 255)

            sim_badge   = " [SIM]"   if sim_mode  else ""
            stall_badge = " [STALL!]" if is_stalled else ""
            label       = f"Mode: {mode}{sim_badge}{stall_badge}"
            label_color = (0, 80, 255) if is_stalled else color

            cv2.putText(frame, label,
                        (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, label_color, 2)
            cv2.putText(frame,
                        f"FPS: {fps_display}  YOLO: {yolo_w.get_yolo_fps():.1f}  [{OV_DEVICE}]",
                        (10, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, f"PAN: {pv:+.2f}  TILT: {tv:+.2f}",
                        (10, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(frame, f"ENC pan={enc_pan:.0f}  tilt={enc_tilt:.0f}",
                        (10, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 180), 1)
            cv2.putText(frame, f"mount={mount_deg:.0f}deg  [+/-/r]",
                        (10, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 255), 1)

            if target:
                x1, y1, x2, y2 = target["xyxy"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cx_t = int((x1 + x2) / 2)
                cy_t = int((y1 + y2) / 2)
                cv2.circle(frame, (cx_t, cy_t), 5, color, -1)
                # Pokaż confidence
                cv2.putText(frame, f"{target['conf']:.2f}",
                            (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            mx, my = fw // 2, fh // 2
            cz = int(DEADZONE_PX * CENTERED_ZONE_MULT)
            cv2.line(frame, (mx - 20, my), (mx + 20, my), (0, 255, 255), 1)
            cv2.line(frame, (mx, my - 20), (mx, my + 20), (0, 255, 255), 1)
            cv2.rectangle(frame, (mx - cz, my - cz), (mx + cz, my + cz), (0, 200, 200), 1)

            if abs(pv) > 0.02:
                arrow_dx = int(np.sign(-pv) * 35)
                cv2.arrowedLine(frame, (fw - 55, 55), (fw - 55 + arrow_dx, 55),
                                (0, 220, 255), 2, tipLength=0.4)

            cv2.imshow("Smart Tracker", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            elif key in (ord('+'), ord('=')):
                mount_deg += 5.0
                logger.info(f"Montaz: {mount_deg:.0f}deg")
            elif key == ord('-'):
                mount_deg -= 5.0
                logger.info(f"Montaz: {mount_deg:.0f}deg")
            elif key == ord('r'):
                mount_deg = 0.0
                logger.info("Montaz: reset -> 0deg")

            elapsed = time.time() - iter_start
            await asyncio.sleep(max(0.0, LOOP_PERIOD - elapsed))

    except KeyboardInterrupt:
        logger.info("Przerwane przez uzytkownika")
    except Exception as e:
        logger.error(f"Blad: {e}", exc_info=True)
    finally:
        logger.info("Sprzatanie...")
        if yolo_w:  yolo_w.stop()
        if buwizz:
            try:
                await buwizz.set_motor_velocity(PORT_PAN,  0.0)
                await buwizz.set_motor_velocity(PORT_TILT, 0.0)
                await buwizz.exit()
                logger.info("BuWizz zamkniety")
            except Exception as e:
                logger.warning(f"Blad zamykania: {e}")
        if cap:
            cap.release()
        cv2.destroyAllWindows()
        logger.info("Gotowe!")


if __name__ == "__main__":
    asyncio.run(main())