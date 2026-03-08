import logging

# Carrega e configura logger e variáveis globais
from config import setup_logging
logger = setup_logging()

from config import (
    BOT_TOKEN, CHAT_IDS, RTSP_BASE_URL,
    YOLO_MODEL, STATIONARY_SECONDS, COOLDOWN_MINUTES,
    ROI_FRACTION, PLATE_CANDIDATE_CAM_INDICES
)

from services.telegram_notifier import TelegramNotifier
from core.stream import CameraStream
from core.tracker import YOLO_DISPONIVEL
from api.routes import init_app

def main():
    logger.info("=" * 60)
    logger.info("Monitor de Câmeras com Detecção de Veículos")
    logger.info(f"  YOLO disponível : {YOLO_DISPONIVEL}")
    logger.info(f"  Modelo          : {YOLO_MODEL}")
    logger.info(f"  Parado após     : {STATIONARY_SECONDS}s")
    logger.info(f"  Cooldown alerta : {COOLDOWN_MINUTES} min")
    logger.info(f"  ROI (abaixo de) : {ROI_FRACTION * 100:.0f}% do frame")
    logger.info("=" * 60)

    # 1. Inicializa Notificador
    notifier = TelegramNotifier(token=BOT_TOKEN, chat_ids=CHAT_IDS)

    # 2. Configura Câmeras
    cameras = []
    urls = [RTSP_BASE_URL.format(i) for i in range(1, 5)]

    # Cira instâncias passando a referência vazia da lista primeiro
    for i, url in enumerate(urls):
        cam = CameraStream(url=url, name=f"Cam {i + 1}", notifier=notifier, all_cameras_ref=cameras)
        cameras.append(cam)
    
    logger.info(f"  Cams p/ placa   : {[cameras[i].name for i in PLATE_CANDIDATE_CAM_INDICES if i < len(cameras)]}")

    # 3. Inicializa e roda a API Flask usando Waitress
    app = init_app(cameras)
    
    from waitress import serve
    logger.info("  Servidor Web    : Waitress (Produção)")
    logger.info("=" * 60)
    serve(app, host='0.0.0.0', port=5000, threads=4)

if __name__ == '__main__':
    main()
