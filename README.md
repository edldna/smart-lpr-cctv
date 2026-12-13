# 🛡️ Smart LPR & CCTV Monitor

> **English summary:** Smart LPR & CCTV Monitor is a real-time computer-vision system for security monitoring and automatic license-plate recognition (ALPR) tuned for Brazilian plate formats (legacy and Mercosul). It processes multiple RTSP camera streams with YOLOv8 for anomaly detection (stationary vehicles, people lingering near vehicles, abandoned objects), picks the camera with the best view of a parked vehicle (sharpness + vehicle area score), and reads the plate with PaddleOCR after CLAHE contrast equalization and Lanczos4 upscaling, validated by regex for Brazilian formats. A spatial anti-duplicate memory prevents repeated alerts for the same vehicle, alerts go out via Telegram with photo and data, and a lightweight Flask dashboard shows the annotated live streams.


Um sistema avançado de Visão Computacional para monitoramento de segurança em tempo real, detecção de anomalias e Reconhecimento Automático de Placas Veiculares (ALPR) otimizado para os padrões de placas do Brasil (Antigo e Mercosul). 


Este projeto processa múltiplos streams de vídeo (RTSP), identifica comportamentos suspeitos e envia alertas ricos e precisos via Telegram, utilizando uma arquitetura que previne falsos positivos e notificações duplicadas.


## 🚀 Principais Funcionalidades


- **Seleção Inteligente de Melhor Ângulo (Multi-Cam):** Quando um veículo estaciona, o sistema avalia simultaneamente todas as câmeras que cobrem a área. Ele calcula um *score* combinando a nitidez (variância do Laplaciano) e a área do veículo para acionar o OCR apenas na câmera com a melhor visibilidade da placa.
- **Reconhecimento Robusto de Placas:** Utiliza **PaddleOCR** aliado a um pipeline de pré-processamento de imagem (Equalização de Histograma CLAHE e Upscaling com Lanczos4) para extrair caracteres de imagens de baixa resolução. Conta com validação via Regex para padrões de placas brasileiras.
- **Detecção de Anomalias (YOLOv8):**
  - 🚗 **Veículos Parados:** Identifica veículos que permanecem imóveis em zonas de interesse.
  - 🕵️♂️ **Comportamento Suspeito:** Detecta pessoas rondando veículos por um tempo predeterminado.
  - 🎒 **Objetos Abandonados:** Alerta sobre mochilas ou malas deixadas sozinhas na cena.
- **Sistema Anti-Duplicata (Spatial Memory):** Implementação de uma grade de memória espacial que impede que o sistema envie dezenas de alertas para o mesmo veículo devido a pequenas variações no *bounding box* (jitter de luminosidade).
- **Dashboard Web (Flask):** Interface leve para monitoramento ao vivo dos streams com anotações de *bounding boxes*, *labels* e status de rastreamento.


## 🧠 Arquitetura do Pipeline


O fluxo de processamento foi desenhado para maximizar a precisão sem sacrificar o desempenho multithreading:


```mermaid
graph TD;
    A[Streams RTSP] --> B(YOLOv8: Detecção de Objetos);
    B --> C{Objeto na ROI?};
    C -- Sim --> D[Tracker Lógico & Máquina de Estados];
    C -- Não --> A;
    D --> E{Anomalia Detectada?};
    E -- Sim --> F[Filtro Anti-Spam Espacial];
    F --> G{É um Veículo?};
    G -- Sim --> H[Avalia Câmeras Candidatas];
    H --> I[Pré-processamento Imagem + PaddleOCR];
    I --> J[Regex Mercosul/Antigo];
    J --> K[API Telegram: Envio de Foto + Dados];
    G -- Não --> K;
```


## 🛠️ Configuração e Execução


Construído de forma modular com `core`, `services` e `api` separados.
- O arquivo principal do servidor é `main.py` rodando sobre **waitress** em produção.
- Segredos num arquivo `.env` dedicado.


### Tecnologias
- **Python 3.12**
- **YOLOv8** (Detecção de Objetos)
- **PaddleOCR** (Leitura de Placas)
- **OpenCV** (Processamento de Vídeo)
- **Flask/Waitress** (Dashboard Web)

## 🚀 Quick Start

Requirements: Python 3.12 and access to RTSP camera streams.

```bash
git clone https://github.com/edldna/smart-lpr-cctv.git
cd smart-lpr-cctv
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file with your Telegram bot token, the chat IDs that should receive alerts, and the base RTSP URL of your cameras (see `config.py` for the expected variables). Then run:

```bash
python main.py
```

The web dashboard is served by Waitress on port 5000.

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
