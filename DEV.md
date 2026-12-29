# Structure

Aiona/
│
├── src/
│   ├── Aiona.Core/
│   ├── Aiona.Audio/
│   ├── Aiona.Wakeword/
│   ├── Aiona.Speech/
│   ├── Aiona.Transcription/
│   ├── Aiona.Dialog/
│   └── Aiona.Host/
│
├── models/
│   ├── wakeword/
│   │   └── aiona.onnx
│   │
│   ├── streaming/
│   │   └── nemotron/
│   │
│   └── transcription/
│       └── whisper/
│
├── config/
│   ├── common.json
│   ├── macos-arm64.json
│   └── linux-arm64.json
│
└── scripts/
    ├── install-mac.sh
    └── install-pi.sh

Aiona/
├── src/
│   ├── Aiona.Core/
│   ├── Aiona.Audio/
│   ├── Aiona.Wakeword/
│   ├── Aiona.Speech/
│   ├── Aiona.Transcription/
│   └── Aiona.Host/
│
├── tests/
│   └── Aiona.Benchmarks/
│
├── services/
│   └── wakeword/
│       ├── worker.py
│       └── requirements.txt
│
├── models/
│   ├── wakeword/
│   ├── vad/
│   └── whisper/
│
├── recordings/
├── config/
└── scripts/