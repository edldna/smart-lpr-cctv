"""
plate_reader.py — Reconhecimento de Placas de Veículos com PaddleOCR
===================================================================
Dependência (instale uma vez):
    pip install paddlepaddle paddleocr

Módulo separado para manter app.py organizado.
Exporta a função `read_plate(frame, vehicle_bbox)` e a flag `OCR_DISPONIVEL`.
"""

import re
import logging
import numpy as np
import cv2

logger = logging.getLogger(__name__)

# ── Carregamento condicional do PaddleOCR ───────────────────────────────────
try:
    from paddleocr import PaddleOCR
    OCR_DISPONIVEL = True
except ImportError:
    OCR_DISPONIVEL = False
    logger.warning(
        "PaddleOCR não instalado. OCR de placas desativado. "
        "Instale com: pip install paddlepaddle paddleocr"
    )

# ── Padrões de placa brasileira ──────────────────────────────────────────────
# Formato antigo: ABC-1234
_PATTERN_OLD     = re.compile(r"[A-Z]{3}[-\s]?\d{4}")
# Formato Mercosul: ABC1D23
_PATTERN_MERCOSUL = re.compile(r"[A-Z]{3}\d[A-Z]\d{2}")


def _is_valid_plate(text: str) -> bool:
    """Verifica se o texto corresponde a um padrão de placa brasileira."""
    text = text.upper().strip()
    return bool(_PATTERN_OLD.search(text) or _PATTERN_MERCOSUL.search(text))


def _extract_plate_text(text: str) -> str:
    """Normaliza o texto extraído para o formato de placa."""
    text = text.upper().replace(" ", "").replace("-", "")
    match = _PATTERN_MERCOSUL.search(text) or _PATTERN_OLD.search(text)
    if match:
        raw = match.group(0).replace(" ", "").replace("-", "")
        # Formata com traço: ABC-1234 ou ABC1D23 (Pode remover o traço se preferir padrão oficial Mercosul puro)
        if len(raw) == 7:
            return f"{raw[:3]}-{raw[3:]}"
    return text


class PlateReader:
    """
    Lê placas de veículos usando PaddleOCR.

    Uso:
        reader = PlateReader()
        plate = reader.read_plate(frame, vehicle_bbox)
        # plate → "ABC-1234" ou None se não encontrou
    """

    # Singleton — o modelo é pesado, carregado uma única vez
    _reader_instance = None
    _lock_obj        = None  # inicializado em __init__ para evitar importação no topo

    def __init__(self):
        import threading
        if PlateReader._lock_obj is None:
            PlateReader._lock_obj = threading.Lock()

        self._reader = self._get_reader()

    def _get_reader(self):
        """Retorna o reader PaddleOCR (singleton, thread-safe)."""
        if not OCR_DISPONIVEL:
            return None
        with PlateReader._lock_obj:
            if PlateReader._reader_instance is None:
                logger.info("Carregando modelo PaddleOCR (primeira vez, pode demorar)...")
                # lang='en' é o mais otimizado para caracteres alfanuméricos puros
                # use_angle_cls=False desativa a detecção de rotação de texto
                import logging as pp_logging
                import sys
                import os
                
                # Silencia o logger nativo do ppocr
                pp_logging.getLogger("ppocr").setLevel(pp_logging.ERROR)
                
                # Redireciona stdout e stderr p/ calar warnings C++ e cache do Paddle
                old_out = sys.stdout
                old_err = sys.stderr
                try:
                    sys.stdout = open(os.devnull, 'w')
                    sys.stderr = open(os.devnull, 'w')
                    PlateReader._reader_instance = PaddleOCR(use_angle_cls=False, lang='en')
                finally:
                    sys.stdout.close()
                    sys.stderr.close()
                    sys.stdout = old_out
                    sys.stderr = old_err
                    
                logger.info("PaddleOCR carregado com sucesso.")
        return PlateReader._reader_instance

    # ── Extração da ROI da placa ─────────────────────────────────────────────

    @staticmethod
    def _get_plate_roi(frame: np.ndarray, vehicle_bbox: list) -> np.ndarray | None:
        """
        Extrai a região da placa a partir do bbox do veículo com pré-processamento.
        """
        h_frame, w_frame = frame.shape[:2]
        x1, y1, x2, y2  = [int(v) for v in vehicle_bbox]

        # Garante limites dentro do frame
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(w_frame, x2); y2 = min(h_frame, y2)

        vehicle_h = y2 - y1
        vehicle_w = x2 - x1
        if vehicle_h < 30 or vehicle_w < 30:
            return None

        # Faixa inferior = últimos 35% do veículo (localização típica da placa traseira/dianteira)
        plate_y1 = y2 - int(vehicle_h * 0.35)
        plate_y2 = y2
        
        # Centraliza horizontalmente
        margin_x   = int(vehicle_w * 0.10)
        plate_x1   = x1 + margin_x
        plate_x2   = x2 - margin_x

        roi = frame[plate_y1:plate_y2, plate_x1:plate_x2]
        if roi.size == 0:
            return None

        # --- PRÉ-PROCESSAMENTO OTIMIZADO PARA PADDLEOCR ---
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # Upscale 3x com Lanczos4 (preserva melhor as bordas dos textos)
        upscaled = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_LANCZOS4)
        
        # Contraste adaptativo (excelente para placas estouradas por farol)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(upscaled)
        
        # O PaddleOCR trabalha melhor com imagens de 3 canais (BGR), 
        # então convertemos a imagem otimizada em tons de cinza de volta para BGR.
        enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

        return enhanced_bgr

    # ── API pública ──────────────────────────────────────────────────────────

    def read_plate(self, frame: np.ndarray, vehicle_bbox: list,
                   min_confidence: float = 0.5) -> str | None:
        """
        Tenta ler a placa do veículo dentro do bbox informado.
        """
        if self._reader is None:
            return None

        roi = self._get_plate_roi(frame, vehicle_bbox)
        if roi is None:
            return None

        try:
            # cls=False pois já definimos na inicialização, agiliza a inferência
            ocr_result = self._reader.ocr(roi, cls=False)
        except Exception as e:
            logger.debug(f"[PlateReader] Erro no OCR: {e}")
            return None

        # O PaddleOCR retorna uma lista aninhada. Se não detectar nada, retorna [None] ou vazio.
        if not ocr_result or ocr_result[0] is None:
            return None

        candidates = []
        # ocr_result[0] contém as linhas detectadas. Formato:
        # [ [[x1,y1], [x2,y1], [x2,y2], [x1,y2]], ('Texto', confiança) ]
        for line in ocr_result[0]:
            box, (text, conf) = line
            
            if conf >= min_confidence and len(text.strip()) >= 4:
                # Remove lixo visual (caracteres especiais que a IA pode ter alucinado)
                clean_text = re.sub(r'[^A-Za-z0-9]', '', text).upper()
                candidates.append(clean_text)

        # Monta texto concatenado (útil se a placa foi lida em duas partes)
        combined = "".join(candidates)

        if _is_valid_plate(combined):
            plate = _extract_plate_text(combined)
            logger.info(f"[PlateReader] Placa lida: {plate}")
            return plate

        # Tenta individualmente caso a concatenação não tenha formado padrão
        for text in candidates:
            if _is_valid_plate(text):
                plate = _extract_plate_text(text)
                logger.info(f"[PlateReader] Placa lida: {plate}")
                return plate

        return None

    def draw_plate_on_frame(self, frame: np.ndarray, bbox: list, plate_text: str):
        """Desenha o texto da placa no frame acima do bbox do veículo."""
        x1, y1, x2, y2 = [int(v) for v in bbox]
        label = f"Placa: {plate_text}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cx = (x1 + x2) // 2 - tw // 2
        cy = max(y1 - 10, th + 4)
        cv2.rectangle(frame, (cx - 4, cy - th - 4), (cx + tw + 4, cy + 4), (0, 200, 0), -1)
        cv2.putText(frame, plate_text, (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)