import cv2
import numpy as np
import time
import threading
import logging
from datetime import datetime

from config import (
    YOLO_MODEL, CONFIDENCE_THRESHOLD, DETECT_CLASSES,
    PERSON_CLASS_IDS, BAG_CLASS_IDS, VEHICLE_CLASS_IDS,
    STATIONARY_SECONDS, PERSON_STATIONARY_SECONDS, BAG_STATIONARY_SECONDS,
    SUSPICIOUS_LOITERING_SECONDS, COOLDOWN_MINUTES,
    POSITION_THRESHOLD, PERSON_POSITION_THRESHOLD, SUSPICIOUS_RADIUS_PX,
    ALERT_POSITION_RADIUS, ALERT_REARM_MINUTES,
    MIN_BBOX_AREA_VEHICLE, MIN_BBOX_AREA_PERSON, MIN_BBOX_AREA_BAG,
    MIN_FRAMES_TO_TRACK, ROI_FRACTION, ROI_FRACTION_PERSON,
    ENABLE_PLATE_OCR, DRAW_BOXES
)
from services.telegram_notifier import TelegramNotifier
from core.camera_utils import select_best_plate_camera
from core.locks import yolo_lock, ocr_lock

try:
    from ultralytics import YOLO
    YOLO_DISPONIVEL = True
except ImportError:
    YOLO_DISPONIVEL = False

try:
    from plate_reader import PlateReader, OCR_DISPONIVEL
except ImportError:
    PlateReader = None
    OCR_DISPONIVEL = False

logger = logging.getLogger(__name__)

class VehicleTracker:
    """
    Gerencia a detecção de veículos (YOLOv8) e o rastreamento de
    veículos parados via subtração de fundo (MOG2).
    """

    _yolo_model = None

    @classmethod
    def _get_yolo(cls):
        if not YOLO_DISPONIVEL:
            return None
        with yolo_lock:
            if cls._yolo_model is None:
                logger.info(f"Carregando modelo YOLO: {YOLO_MODEL} ...")
                cls._yolo_model = YOLO(YOLO_MODEL)
                logger.info("Modelo YOLO carregado com sucesso.")
        return cls._yolo_model

    @classmethod
    def get_plate_reader(cls):
        if not ENABLE_PLATE_OCR or not OCR_DISPONIVEL or PlateReader is None:
            return None
        # Proteção extra para garantir que só criamos 1 instância
        with ocr_lock:
            try:
                if not hasattr(cls, '_plate_reader') or cls._plate_reader is None:
                    cls._plate_reader = PlateReader()
                    logger.info("PlateReader OCR iniciado e pronto.")
                return cls._plate_reader
            except Exception as e:
                logger.error(f"Erro ao instanciar PlateReader: {e}")
                return None

    def __init__(self, camera_name: str, notifier: TelegramNotifier, all_cameras_ref: list):
        self.camera_name       = camera_name
        self.notifier          = notifier
        self.all_cameras       = all_cameras_ref # Referência para a lista global de câmeras
        self._tracked_vehicles = {}
        self._track_lock       = threading.Lock()

        self._alerted_positions: dict = {}

        self.yolo = self._get_yolo()
        self.plate_reader = self.get_plate_reader()
        logger.info(f"[{self.camera_name}] VehicleTracker iniciado. YOLO: {'ativo' if self.yolo else 'inativo'}")

    def _pos_key(self, center: tuple) -> str:
        return f"{round(center[0] / 100)}_{round(center[1] / 100)}"

    def _is_position_alerted(self, center: tuple) -> bool:
        now = time.time()
        rearm_secs = ALERT_REARM_MINUTES * 60
        for rec in self._alerted_positions.values():
            if self._distance(center, rec["center"]) < ALERT_POSITION_RADIUS:
                if now - rec["last_alert"] < rearm_secs:
                    return True
        return False

    def _register_alert_position(self, center: tuple):
        key = self._pos_key(center)
        self._alerted_positions[key] = {"center": center, "last_alert": time.time()}

    def _expire_alerted_positions(self):
        now = time.time()
        rearm_secs = ALERT_REARM_MINUTES * 60
        expired = [k for k, v in self._alerted_positions.items()
                   if now - v["last_alert"] >= rearm_secs]
        for k in expired:
            del self._alerted_positions[k]

    def _in_roi(self, bbox, frame_height: int, cls_id: int) -> bool:
        x1, y1, x2, y2 = bbox
        threshold = ROI_FRACTION_PERSON if cls_id in PERSON_CLASS_IDS else ROI_FRACTION
        return y2 > frame_height * threshold

    def _bbox_key(self, bbox) -> str:
        x1, y1, x2, y2 = bbox
        return f"{round(x1/50)}_{round(y1/50)}_{round(x2/50)}_{round(y2/50)}"

    @staticmethod
    def _get_center(bbox) -> tuple:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @staticmethod
    def _distance(c1: tuple, c2: tuple) -> float:
        return ((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2) ** 0.5

    def _send_alert(self, frame: np.ndarray, bbox, confidence: float, label: str,
                    cls_id: int, vehicle_center: tuple = None):
        is_person  = cls_id in PERSON_CLASS_IDS
        is_bag     = cls_id in BAG_CLASS_IDS
        is_vehicle = cls_id in VEHICLE_CLASS_IDS

        if is_vehicle and vehicle_center is not None:
            if self._is_position_alerted(vehicle_center):
                return
            self._register_alert_position(vehicle_center)
        
        if not is_vehicle:
            now = time.time()
            if not hasattr(self, '_last_alert_time'):
                self._last_alert_time = 0.0
            if now - self._last_alert_time < COOLDOWN_MINUTES * 60:
                return
            self._last_alert_time = now

        alert_frame    = frame
        alert_cam_name = self.camera_name
        alert_bbox     = bbox

        if is_vehicle and self.yolo is not None:
            alert_frame, alert_cam_name, selected_bbox = select_best_plate_camera(
                yolo_model=self.yolo,
                fallback_frame=frame,
                fallback_cam_name=self.camera_name,
                fallback_bbox=bbox,
                all_cameras=self.all_cameras
            )
            if selected_bbox is not None:
                alert_bbox = selected_bbox

        plate_text = None
        if not is_person and not is_bag and ENABLE_PLATE_OCR and self.plate_reader is not None:
            with ocr_lock:
                plate_text = self.plate_reader.read_plate(alert_frame, alert_bbox)

        annotated_alert = alert_frame.copy()
        ts_str          = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if "Abandonado" in label:
            tipo_txt = "ABANDONADO"
        elif "Suspeita" in label:
            tipo_txt = "SUSPEITA"
        elif is_person:
            tipo_txt = "próxima"
        else:
            tipo_txt = "parado"

        caption_img = f"ALERTA: {label} {tipo_txt} | {alert_cam_name} | {ts_str} | conf: {confidence:.0%}"
        if plate_text:
            caption_img += f" | Placa: {plate_text}"

        cv2.putText(annotated_alert, caption_img, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

        x1, y1, x2, y2 = [int(v) for v in alert_bbox]
        cv2.rectangle(annotated_alert, (x1, y1), (x2, y2), (0, 0, 255), 3)

        if plate_text and self.plate_reader is not None:
            self.plate_reader.draw_plate_on_frame(annotated_alert, alert_bbox, plate_text)

        ret, jpeg = cv2.imencode('.jpg', annotated_alert, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            return

        # Ajuste: Exibe a placa ou informa explicitamente que não foi lida
        plate_str = plate_text if plate_text else "Não identificada ❌"
        plate_line = f"\n🔢 Placa: *{plate_str}*"

        if "Objeto Abandonado" in label:
            telegram_caption = (
                f"🎒 *Alerta de Objeto Abandonado!*\n"
                f"📷 Câmera: *{alert_cam_name}*\n"
                f"⚠️ Detalhe: *{label} estática por > {BAG_STATIONARY_SECONDS}s*\n"
                f"📊 Confiança: *{confidence:.0%}*\n"
                f"🕐 Horário: *{ts_str}*"
            )
            logger.warning(f"[ALERTA] Objeto Abandonado em {alert_cam_name} às {ts_str}")

        elif "Pessoa Suspeita" in label:
            telegram_caption = (
                f"🕵️‍♂️ *Alerta de Comportamento Suspeito!*\n"
                f"📷 Câmera: *{alert_cam_name}*\n"
                f"⚠️ Detalhe: *Indivíduo rondando veículo por > {SUSPICIOUS_LOITERING_SECONDS}s*\n"
                f"📊 Confiança: *{confidence:.0%}*\n"
                f"🕐 Horário: *{ts_str}*"
            )
            logger.warning(f"[ALERTA] Pessoa Suspeita em {alert_cam_name} às {ts_str}")

        elif is_person:
            telegram_caption = (
                f"🚨 *Pessoa detectada próxima à câmera!*\n"
                f"📷 Câmera: *{alert_cam_name}*\n"
                f"🚶 Tipo: *{label}*\n"
                f"📊 Confiança: *{confidence:.0%}*\n"
                f"🕐 Horário: *{ts_str}*"
            )
            logger.warning(f"[ALERTA] Pessoa detectada em {alert_cam_name} às {ts_str}")

        else:
            telegram_caption = (
                f"🚨 *Veículo parado detectado!*\n"
                f"📷 Câmera do alerta: *{self.camera_name}*\n"
                f"📸 Foto da placa via: *{alert_cam_name}*\n"
                f"🚗 Tipo: *{label}*\n"
                f"{plate_line}\n"
                f"📊 Confiança: *{confidence:.0%}*\n"
                f"🕐 Horário: *{ts_str}*"
            ).strip("\n")
            plate_log = f" | Placa: {plate_text}" if plate_text else ""
            logger.warning(f"[ALERTA] {label} parado detectado por {self.camera_name}, "
                           f"foto enviada de {alert_cam_name} às {ts_str}{plate_log}")

        self.notifier.send_photo(jpeg.tobytes(), telegram_caption)

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame is None:
            return frame

        annotated = frame.copy()
        h, w = frame.shape[:2]

        if self.yolo is None:
            return annotated

        try:
            with yolo_lock:
                results = self.yolo.predict(
                    source=frame,
                    conf=CONFIDENCE_THRESHOLD,
                    classes=list(DETECT_CLASSES.keys()),
                    verbose=False,
                    stream=False
                )
        except Exception as e:
            logger.error(f"[{self.camera_name}] Erro no YOLO: {e}")
            return annotated

        now         = time.time()
        active_keys = set()

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id     = int(box.cls[0])
                confidence = float(box.conf[0])
                label      = DETECT_CLASSES.get(cls_id, "Objeto")
                bbox       = box.xyxy[0].tolist()

                x1b, y1b, x2b, y2b = bbox
                bbox_area = (x2b - x1b) * (y2b - y1b)

                if cls_id in VEHICLE_CLASS_IDS and bbox_area < MIN_BBOX_AREA_VEHICLE:
                    continue
                elif cls_id in PERSON_CLASS_IDS and bbox_area < MIN_BBOX_AREA_PERSON:
                    continue
                elif cls_id in BAG_CLASS_IDS and bbox_area < MIN_BBOX_AREA_BAG:
                    continue

                if not self._in_roi(bbox, h, cls_id):
                    if DRAW_BOXES:
                        x1, y1, x2, y2 = [int(v) for v in bbox]
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (128, 128, 128), 1)
                    continue

                center = self._get_center(bbox)
                key    = self._bbox_key(bbox)

                with self._track_lock:
                    if key not in self._tracked_vehicles:
                        self._tracked_vehicles[key] = {
                            "first_seen":    now,
                            "last_moved":    now,
                            "center":        center,
                            "anchor_center": center,
                            "label":         label,
                            "confidence":    confidence,
                            "bbox":          bbox,
                            "frames_seen":   1,
                        }
                    else:
                        entry        = self._tracked_vehicles[key]
                        anchor       = (float(entry["anchor_center"][0]), float(entry["anchor_center"][1]))
                        center       = (float(center[0]), float(center[1]))
                        displacement = self._distance(center, anchor)

                        move_thresh = PERSON_POSITION_THRESHOLD if cls_id in PERSON_CLASS_IDS else POSITION_THRESHOLD

                        entry["frames_seen"] = int(entry.get("frames_seen", 0)) + 1

                        if displacement > move_thresh:
                            entry["last_moved"]    = now
                            entry["anchor_center"] = center

                        entry["confidence"] = confidence
                        entry["bbox"]       = bbox
                        prev_c = entry["center"]
                        entry["center"] = (prev_c[0] * 0.8 + center[0] * 0.2,
                                           prev_c[1] * 0.8 + center[1] * 0.2)

                    active_keys.add(key)
                    entry       = self._tracked_vehicles[key]
                    frames_seen = int(entry.get("frames_seen", 1))

                    if frames_seen < MIN_FRAMES_TO_TRACK:
                        if DRAW_BOXES:
                            x1, y1, x2, y2 = [int(v) for v in bbox]
                            cv2.rectangle(annotated, (x1, y1), (x2, y2), (180, 180, 180), 1)
                            cv2.putText(annotated, f"? {label} ({frames_seen}/{MIN_FRAMES_TO_TRACK})",
                                        (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                                        0.45, (180, 180, 180), 1, cv2.LINE_AA)
                        continue

            tracked_vehicles_list = [
                v for k, v in self._tracked_vehicles.items()
                if k in active_keys and any(
                    lbl in v["label"] for lbl in ["Carro", "Moto", "Caminhão", "Ônibus"]
                )
            ]
            current_persons_centers = (
                [self._get_center(box.xyxy[0].tolist()) for box in results[0].boxes
                 if int(box.cls[0]) in PERSON_CLASS_IDS]
                if results[0].boxes else []
            )

            for key in active_keys:
                entry = self._tracked_vehicles[key]
                if int(entry.get("frames_seen", 1)) < MIN_FRAMES_TO_TRACK:
                    continue

                cls_id = -1
                for _id, _lbl in DETECT_CLASSES.items():
                    if _lbl == entry["label"]:
                        cls_id = _id
                        break

                stationary_secs = now - float(entry["last_moved"])
                is_person  = cls_id in PERSON_CLASS_IDS
                is_bag     = cls_id in BAG_CLASS_IDS
                is_vehicle = cls_id in VEHICLE_CLASS_IDS

                status_txt = "Movendo"
                color      = (0, 255, 0)
                should_alert = False
                alert_label  = entry["label"]

                ex1, ey1, ex2, ey2 = entry["bbox"]
                b_area = int((ex2 - ex1) * (ey2 - ey1))

                if is_bag:
                    near_person = any(
                        self._distance(entry["center"], pc) < 100
                        for pc in current_persons_centers
                    )
                    if near_person:
                        entry["last_moved"] = now
                        status_txt = "Com pessoa"
                        color      = (150, 150, 150)
                    else:
                        if stationary_secs >= BAG_STATIONARY_SECONDS:
                            status_txt   = f"ABANDONADO {stationary_secs:.0f}s"
                            color        = (0, 0, 255)
                            should_alert = True
                            alert_label  = f"Objeto Abandonado ({entry['label']})"
                        else:
                            status_txt = f"Solto {stationary_secs:.0f}s"
                            color      = (0, 165, 255)

                elif is_person:
                    near_vehicle  = any(
                        self._distance(entry["center"], v["center"]) < SUSPICIOUS_RADIUS_PX
                        for v in tracked_vehicles_list
                    )
                    time_tracked = now - float(entry["first_seen"])

                    if near_vehicle and time_tracked >= SUSPICIOUS_LOITERING_SECONDS:
                        status_txt   = f"SUSPEITO {time_tracked:.0f}s"
                        color        = (0, 0, 255)
                        should_alert = True
                        alert_label  = "Pessoa Suspeita (Rondando Veículo)"
                    elif stationary_secs >= PERSON_STATIONARY_SECONDS:
                        status_txt   = f"PARADA {stationary_secs:.0f}s"
                        color        = (0, 0, 255)
                        should_alert = True
                        alert_label  = "Pessoa Parada"
                    elif near_vehicle:
                        status_txt = f"Aproximando {time_tracked:.0f}s"
                        color      = (0, 165, 255)
                    elif stationary_secs >= 3:
                        status_txt = f"Parada {stationary_secs:.0f}s"
                        color      = (255, 255, 0)

                elif is_vehicle:
                    if stationary_secs >= STATIONARY_SECONDS:
                        status_txt   = f"PARADO {stationary_secs:.0f}s"
                        color        = (0, 0, 255)
                        should_alert = True
                    elif stationary_secs >= STATIONARY_SECONDS * 0.5:
                        status_txt = f"Parando {stationary_secs:.0f}s"
                        color      = (0, 165, 255)
                    elif stationary_secs >= 3:
                        status_txt = f"Parado {stationary_secs:.0f}s"
                        color      = (255, 255, 0)

                if should_alert:
                    self._send_alert(frame, entry["bbox"], entry["confidence"], alert_label, cls_id,
                                         vehicle_center=entry["center"])

                if DRAW_BOXES:
                    x1, y1, x2, y2 = [int(v) for v in entry["bbox"]]
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    text = f"{entry['label']} {entry['confidence']:.0%} | Area: {b_area} | {status_txt}"
                    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                    cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
                    cv2.putText(annotated, text, (x1 + 2, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        with self._track_lock:
            for key in list(self._tracked_vehicles.keys()):
                if key not in active_keys:
                    del self._tracked_vehicles[key]

        self._expire_alerted_positions()

        roi_y = int(h * ROI_FRACTION)
        cv2.line(annotated, (0, roi_y), (w, roi_y), (255, 255, 0), 1)
        cv2.putText(annotated, "ROI", (5, roi_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        return annotated
