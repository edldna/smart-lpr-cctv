import os
import logging
from dotenv import load_dotenv

# Desativa check de hosters do PaddleOCR para acelerar inicialização
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

# Carrega variáveis do .env
load_dotenv()

# --- Telegram ---
BOT_TOKEN = os.getenv("BOT_TOKEN", "")
_chat_ids_str = os.getenv("CHAT_IDS", "")
CHAT_IDS = [int(cid.strip()) for cid in _chat_ids_str.split(",")] if _chat_ids_str else []

# Variáveis do Bot de Registro
WAITING_PASSWORD = int(os.getenv("WAITING_PASSWORD", "1"))
SECRET_PASSWORD_HASH = os.getenv("SECRET_PASSWORD_HASH", "").strip('"\'')
AUTHORIZED_USERS_FILE = os.getenv("AUTHORIZED_USERS_FILE", "users_autorizados.txt")

# --- Câmeras ---
RTSP_BASE_URL = os.getenv("RTSP_BASE_URL", "")

# --- YOLO ---
YOLO_MODEL           = "models/yolov8n.pt" if os.path.exists("models/yolov8n.pt") else "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.55

# --- OCR de Placas ---
ENABLE_PLATE_OCR = True

# Classes YOLO a detectar (COCO dataset)
DETECT_CLASSES  = {
    0: "Pessoa", 2: "Carro", 3: "Moto", 5: "Ônibus", 7: "Caminhão",
    24: "Mochila", 26: "Bolsa", 28: "Mala"
}
PERSON_CLASS_IDS  = {0}
BAG_CLASS_IDS     = {24, 26, 28}
VEHICLE_CLASS_IDS = {2, 3, 5, 7}

# --- Detecção de veículo parado e anomalias ---
STATIONARY_SECONDS           = 15
PERSON_STATIONARY_SECONDS    = 15
BAG_STATIONARY_SECONDS       = 60
SUSPICIOUS_LOITERING_SECONDS = 15
COOLDOWN_MINUTES             = 5

POSITION_THRESHOLD        = 40
PERSON_POSITION_THRESHOLD = 150
SUSPICIOUS_RADIUS_PX      = 150

# --- Anti-duplicata por posição de veículo ---
ALERT_POSITION_RADIUS = 120   # pixels
ALERT_REARM_MINUTES = 30      # minutos

# --- Filtros anti-falso-positivo ---
MIN_BBOX_AREA_VEHICLE = 10000
MIN_BBOX_AREA_PERSON  = 4000
MIN_BBOX_AREA_BAG     = 2000

MIN_FRAMES_TO_TRACK = 5

# --- Região de Interesse (ROI) ---
ROI_FRACTION        = 0.40
ROI_FRACTION_PERSON = 0.0

# --- Câmeras usadas na seleção de melhor visibilidade de placa ---
PLATE_CANDIDATE_CAM_INDICES = [1, 2] # Câmera 2 = índice 1 | Câmera 3 = índice 2

# --- UI / Interface ---
DRAW_BOXES = True

# --- Logging ---
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
LOG_FILE = "logs/app.log"

def setup_logging():
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATEFMT,
        handlers=[
            logging.FileHandler(LOG_FILE),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)
