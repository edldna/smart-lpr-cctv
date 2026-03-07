import cv2
import numpy as np
import logging
from config import MIN_BBOX_AREA_VEHICLE, VEHICLE_CLASS_IDS, PLATE_CANDIDATE_CAM_INDICES
from core.locks import yolo_lock

logger = logging.getLogger(__name__)

def score_plate_visibility(frame: np.ndarray, bbox: list) -> float:
    """
    Pontua a visibilidade da região de placa de um veículo num frame.
    Calcula nitidez pelo desvio-padrão do Laplaciano e área normalizada do bbox.
    """
    if frame is None:
        return 0.0

    x1, y1, x2, y2 = [int(v) for v in bbox]
    fh, fw = frame.shape[:2]

    # Garante limites dentro do frame
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)

    bbox_w = x2 - x1
    bbox_h = y2 - y1
    if bbox_w <= 0 or bbox_h <= 0:
        return 0.0

    # Recorte da região de placa: terço inferior do bbox
    plate_y1 = y1 + int(bbox_h * 0.65)
    plate_y2 = y2
    plate_x1 = x1 + int(bbox_w * 0.10)
    plate_x2 = x2 - int(bbox_w * 0.10)

    plate_crop = frame[plate_y1:plate_y2, plate_x1:plate_x2]
    if plate_crop.size == 0:
        return 0.0

    # Nitidez via variância do Laplaciano
    gray      = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Área normalizada
    area_norm = min((bbox_w * bbox_h) / 50_000.0, 1.0)
    score = (sharpness * 0.4) + (area_norm * 1_500 * 0.6)
    
    return score


def select_best_plate_camera(
    yolo_model,
    fallback_frame: np.ndarray,
    fallback_cam_name: str,
    fallback_bbox: list,
    all_cameras: list
) -> tuple:
    """
    Avalia as câmeras candidatas e retorna o frame, nome da câmera e bbox do veículo
    com melhor visibilidade de placa.
    """
    if yolo_model is None or not all_cameras:
        return fallback_frame, fallback_cam_name, fallback_bbox

    PLATE_SCAN_CONF = 0.20
    fallback_score = score_plate_visibility(fallback_frame, fallback_bbox)

    candidates = [{
        "frame":    fallback_frame,
        "cam_name": fallback_cam_name,
        "bbox":     fallback_bbox,
        "score":    fallback_score,
        "is_fallback": True,
    }]
    logger.info(f"[PlateSelector] {fallback_cam_name} (detectou alerta) → score={fallback_score:.1f}")

    for idx in PLATE_CANDIDATE_CAM_INDICES:
        if idx >= len(all_cameras):
            continue

        cam = all_cameras[idx]
        if cam.name == fallback_cam_name:
            continue

        raw = cam.get_raw_frame()
        if raw is None:
            logger.warning(f"[PlateSelector] {cam.name}: sem frame disponível.")
            continue

        try:
            with yolo_lock:
                results = yolo_model.predict(
                    source=raw,
                    conf=PLATE_SCAN_CONF,
                    classes=list(VEHICLE_CLASS_IDS),
                    verbose=False,
                    stream=False,
                )
        except Exception as e:
            logger.error(f"[PlateSelector] Erro YOLO em {cam.name}: {e}")
            continue

        best_score = 0.0
        best_bbox  = None

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                bbox = box.xyxy[0].tolist()
                x1b, y1b, x2b, y2b = bbox
                if (x2b - x1b) * (y2b - y1b) < MIN_BBOX_AREA_VEHICLE:
                    continue
                s = score_plate_visibility(raw, bbox)
                if s > best_score:
                    best_score = s
                    best_bbox  = bbox

        if best_bbox is not None:
            candidates.append({
                "frame":       raw,
                "cam_name":    cam.name,
                "bbox":        best_bbox,
                "score":       best_score,
                "is_fallback": False,
            })
            logger.info(f"[PlateSelector] {cam.name} → score={best_score:.1f}")
        else:
            logger.info(f"[PlateSelector] {cam.name} → nenhum veículo detectado (conf<{PLATE_SCAN_CONF}).")

    best = max(candidates, key=lambda c: (c["score"], c["is_fallback"]))

    if best["is_fallback"]:
        logger.info(f"[PlateSelector] ✅ Mantida câmera do alerta: {best['cam_name']} (score={best['score']:.1f})")
    else:
        logger.info(f"[PlateSelector] ✅ Melhor câmera: {best['cam_name']} "
                    f"(score={best['score']:.1f} vs {fallback_cam_name} score={fallback_score:.1f})")

    return best["frame"], best["cam_name"], best["bbox"]
