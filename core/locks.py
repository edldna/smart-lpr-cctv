import threading

# Locks globais para garantir que modelos não thread-safe (YOLO, PaddleOCR) 
# não causem crash (core dumped, SIGABRT) quando várias câmeras acessarem
# a inferência simultaneamente.

yolo_lock = threading.RLock()
ocr_lock = threading.RLock()
