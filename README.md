# 🛡️ Smart LPR & CCTV Monitor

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
