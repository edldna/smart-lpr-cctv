import requests
import threading
import io
import logging

logger = logging.getLogger(__name__)

class TelegramNotifier:
    """Envia fotos e mensagens para o Telegram via API HTTP direta."""

    def __init__(self, token: str, chat_ids: list):
        self.token    = token
        self.chat_ids = [str(cid) for cid in (chat_ids if isinstance(chat_ids, (list, tuple)) else [chat_ids])]
        self.base_url = f"https://api.telegram.org/bot{token}"
        self._valid   = self._check_token()

    def _check_token(self) -> bool:
        if not self.token or self.token == "SEU_TOKEN_AQUI":
            logger.warning("Token do Telegram não configurado. Notificações desativadas.")
            return False
        try:
            r = requests.get(f"{self.base_url}/getMe", timeout=5)
            if r.ok:
                bot_name = r.json().get("result", {}).get("username", "desconhecido")
                logger.info(f"Telegram conectado: @{bot_name}")
                return True
        except Exception as e:
            logger.error(f"Erro ao verificar token Telegram: {e}")
        return False

    def send_photo(self, image_bytes: bytes, caption: str):
        if not self._valid:
            return
        threading.Thread(
            target=self._send_photo_sync,
            args=(image_bytes, caption),
            daemon=True
        ).start()

    def _send_photo_sync(self, image_bytes: bytes, caption: str):
        url = f"{self.base_url}/sendPhoto"
        for chat_id in self.chat_ids:
            try:
                files = {"photo": ("alert.jpg", io.BytesIO(image_bytes), "image/jpeg")}
                data  = {"chat_id": chat_id, "caption": caption}
                r     = requests.post(url, files=files, data=data, timeout=15)
                if r.ok:
                    logger.info(f"📸 Foto enviada ao Telegram para chat_id {chat_id}")
                else:
                    logger.error(f"Falha ao enviar para {chat_id}: {r.text}")
            except Exception as e:
                logger.error(f"Erro ao enviar foto para {chat_id}: {e}")
