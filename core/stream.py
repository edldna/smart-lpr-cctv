import cv2
import threading
import time
import numpy as np
import logging

from core.tracker import VehicleTracker
from services.telegram_notifier import TelegramNotifier

logger = logging.getLogger(__name__)

class CameraStream:
    """
    Gerencia captura de stream RTSP, processa frames com detecção
    de veículos e fornece frames JPEG para streaming.
    """

    def __init__(self, url: str, name: str, notifier: TelegramNotifier, all_cameras_ref: list):
        self.url    = url
        self.name   = name
        self.stream = cv2.VideoCapture(url)
        self.stopped = False

        self.jpeg_frame = None
        self.raw_frame  = None
        self.lock       = threading.Lock()

        self.tracker = VehicleTracker(
            camera_name=self.name, 
            notifier=notifier, 
            all_cameras_ref=all_cameras_ref
        )

        threading.Thread(target=self.update, args=(), daemon=True).start()
        logger.info(f"[{self.name}] Stream iniciado: {url}")

    def update(self):
        while not self.stopped:
            if not self.stream.isOpened():
                logger.warning(f"[{self.name}] Stream perdido. Reconectando em 5s...")
                self.stream.release()
                time.sleep(5)
                self.stream = cv2.VideoCapture(self.url)
                continue

            grabbed, frame = self.stream.read()
            if not grabbed:
                time.sleep(0.1)
                continue

            frame_resized = cv2.resize(frame, (960, 540))

            with self.lock:
                self.raw_frame = frame_resized.copy()

            try:
                frame_annotated = self.tracker.process_frame(frame_resized)
            except Exception as e:
                logger.error(f"[{self.name}] Erro no tracker: {e}")
                frame_annotated = frame_resized

            ret, jpeg = cv2.imencode('.jpg', frame_annotated,
                                     [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ret:
                with self.lock:
                    self.jpeg_frame = jpeg.tobytes()

    def get_raw_frame(self) -> np.ndarray | None:
        """Retorna uma cópia do frame bruto mais recente (sem anotações YOLO)."""
        with self.lock:
            if self.raw_frame is not None:
                return self.raw_frame.copy()
        return None

    def get_jpeg_frame(self) -> bytes:
        with self.lock:
            if self.jpeg_frame:
                return self.jpeg_frame

        placeholder = np.zeros((540, 960, 3), np.uint8)
        cv2.putText(placeholder, f"Aguardando sinal — {self.name}",
                    (200, 270), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        _, jpeg = cv2.imencode('.jpg', placeholder)
        return jpeg.tobytes()

    def stop(self):
        self.stopped = True
        self.stream.release()
        logger.info(f"[{self.name}] Stream encerrado.")
