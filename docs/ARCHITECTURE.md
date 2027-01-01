# Aiona Target Architecture (.NET 10 Brain Coordinator)

> **"Aiona — The omnipresent intelligence that permeates and connects everything."**

> [!NOTE]
> **Implementation Snapshot (2027-01-01)**: **Overall `.NET 10` Target Architecture: ~66% Implemented** (`15/15` passing xUnit tests in `tests/Aiona.Tests`, full NativeAOT compilation verified for `Aiona.Console` and `Aiona.Host`). Core Brain FSM, 6-tier SQLite memory, Ollama streaming, Speaker/Tool policy gates, headless Wakeword worker, and DEV Audio Archive are live; Speaker/STT/TTS worker IPC streaming, external MCP client transport, and UI client migration remain in progress.

This document tracks both the **target architecture** and **current implementation status** as Aiona evolves from the Python prototyping UI ([services/ui](../services/ui/engine.py)) into the **C# .NET 10 NativeAOT central coordinator ("Brain")** connected to local audio/ML workers, cognitive memory, an extensible tool/MCP ecosystem, and multi-surface UIs.

## Companion Documents

- [Memory Architecture](MEMORY.md) — 6-tier cognitive memory model, hybrid retrieval, privacy scoping, and consolidation lifecycle (`~80%`).
- [Tooling, MCP & Safety Model](TOOLING.md) — Tool taxonomy, Model Context Protocol (MCP) integration, speaker-gated authorization, and async execution (`~65%`).
- [Worker Protocols & Configuration](PROTOCOLS.md) — IPC/gRPC contracts between `.NET 10` Brain and Python/ONNX workers, streaming audio, Audio Archive, and unified config (`~50%`).
- [Future Capabilities & Eval Roadmap](FUTURE_IDEAS.md) — Voice barge-in with AEC, earcons, multi-room satellites, multimodal vision, and active wake-word learning (`~15%`).

---

## 1. Implementation Status & Progress Dashboard

```mermaid
xychart-beta
    title "Aiona Architecture Implementation Progress (%)"
    x-axis ["Core", "Console", "Memory", "Brain", "Llm", "Host", "Tools", "Workers", "AppHost"]
    y-axis "Completion (%)" 0 --> 100
    bar [95, 85, 80, 75, 70, 70, 65, 50, 0]
```

| Area / Project | Status | Progress | Implemented Today | Remaining Work |
|---|---|---|---|---|
| **[Aiona.Core](../src/Aiona.Core/Aiona.Core.csproj)** | Implemented | `█████████░` **95%** | Domain types (`BrainMode`, `BrainStateSnapshot`, `SpeakerIdentity`, `TurnContext`, `CoronaTelemetry`), `AiRegistryDocument` + AOT loader, `BrainOptions`, `AudioArchiveOptions` & `AionaEnvironment`, Serilog bootstrap, `PlatformEnvironmentInfo` (Win/Mac/Linux/RPi) | Optional key-vault / `Charon.Core` encryption wiring for sensitive host stores |
| **[Aiona.Console](../src/Aiona.Console/Aiona.Console.csproj)** | Implemented | `████████░░` **85%** | NativeAOT `Aiona` CLI (`doctor`, `registry`, `demo`), cross-platform diagnostic discovery | Interactive REPL, live audio test commands, eval runner CLI |
| **[Aiona.Memory](../src/Aiona.Memory/Aiona.Memory.csproj)** | Implemented (Core) | `████████░░` **80%** | All 6 tier stores (`Sensory`, `Working`, `SqliteEpisodic` w/ FTS5 + vector cosine & speaker isolation, `SqliteSemantic` w/ temporal superseding, `SqliteProcedural`, `SqliteProspective`), `HybridMemoryRetriever`, `SessionMemoryConsolidator` | Scheduled idle sleep-cycle compaction, LLM triple extraction, local Markdown/Obsidian RAG indexer, at-rest DB encryption |
| **[Aiona.Brain](../src/Aiona.Brain/Aiona.Brain.csproj)** | Partial | `███████░░░` **75%** | `AionaBrainEngine` FSM (`Standby`, `ActiveListening`, `Thinking`, `Speaking`, `Registering`), wakeword stripping, DE/EN language detection, `StateStream` events, barge-in `CancellationToken` abort, inactivity standby timer | In-turn LLM tool-call execution loop (`ChatToolCall` -> `IToolRegistry` -> follow-up stream), Tier-2 spoken confirmation prompt state, audio-onset barge-in |
| **[Aiona.Llm](../src/Aiona.Llm/Aiona.Llm.csproj)** | Partial | `███████░░░` **70%** | `RegistryLlmRouter` (local-only & privacy enforcement), `OllamaChatClient` HTTP NDJSON streaming + `<think>`/Markdown cleanup (`OllamaJsonContext`), `SentenceChunker` streaming splitter | Wiring `/api/embed` (`bge-m3`) automatically into Brain memory writes/recalls, pre-turn intent router (`router` profile), PII-redacted cloud adapters |
| **[Aiona.Host](../src/Aiona.Host/Aiona.Host.csproj)** | Partial | `███████░░░` **70%** | NativeAOT ASP.NET Core minimal API, `WakewordActivationHostedService`, `BrainInactivityMonitorWorker`, `WorkerSupervisorHostedService`, endpoints (`/healthz`, `/api/state`, `/api/mode`, `/api/chat`, `/api/wakeword`, `/api/barge-in`, `/api/tools`, `/api/workers`, `/api/registry`, `/api/memory/recall`, `/api/events` SSE, `/api/audio-archive*`), DEV/Prod `launchSettings.json` | SignalR hub, OpenTelemetry OTLP export, `POST /api/speaker/register`, migrating Web & PySide6 UIs to target `Aiona.Host` |
| **[Aiona.Tools](../src/Aiona.Tools/Aiona.Tools.csproj)** | Partial | `██████░░░░` **65%** | `AionaToolRegistry` (2-stage relevance filter), `SpeakerToolPolicyEvaluator` (Tier 0–3 trust enforcement & bound confirmation nonces), 3 built-ins (`aiona.system.status`, `aiona.memory.forget_recent`, `aiona.memory.remind`), MCP schema records | Live `ModelContextProtocol` client host (`stdio`/`SSE`/HTTP), self-config & async `BackgroundTaskTool` built-ins |
| **[Aiona.Workers](../src/Aiona.Workers/Aiona.Workers.csproj) + `services/*`** | Partial | `█████░░░░░` **50%** | Headless `services/wakeword/worker.py` + `PythonWakewordWorker` subprocess supervision, `InMemoryWakewordWorker`, matching-only `WakewordAudioArchiveStore` / `audio_archive.py` (DEV default `true`), `CrossPlatformWorkerSupervisor` endpoint discovery, `InMemoryTtsWorker`, plus full standalone Python `speaker`, `tts`, `stt`, `ui` | Live UDS/gRPC workers for `SpeakerWorker`, `SttWorker`, and streaming `TtsWorker` (Piper/Chatterbox + Corona FFT back to Brain) |
| **`Aiona.AppHost`** | Planned | `░░░░░░░░░░` **0%** | Architecture spec only | `.NET Aspire` AppHost project orchestrating Brain, Python workers, Ollama health checks, and telemetry dashboard |

---

## 2. Architectural Principles

1. **C# .NET 10 NativeAOT as the Control Plane ("Brain")**: Strongly typed state machines, `System.Threading.Channels` pipelines, dependency injection, registry-driven routing, memory management, tool policy enforcement, background consolidation/scheduling, and HTTP/SSE/SignalR gateways run natively in `.NET 10` (`PublishAot = true`, Serilog structured logging).
2. **Specialized Edge & Inference Workers**: Wake-word detection ([services/wakeword](../services/wakeword/worker.py)), speaker embeddings ([services/speaker](../services/speaker/identify.py)), Whisper STT ([stt.py](../services/ui/stt.py)), and Piper / Chatterbox V3 TTS ([services/tts](../services/tts/speak.py)) stay isolated as dedicated local workers behind narrow AOT-safe contracts.
3. **Local-First & Privacy-by-Design**: All core sensing, memory, and primary reasoning run locally (`Ollama` + SQLite + ONNX). Optional external cloud models or external tools sit behind explicit speaker-verified policy gates (`RegistryLlmRouter`, `SpeakerToolPolicyEvaluator`).
4. **Speaker-Aware Continuity**: Every utterance, memory record, and tool permission carries `SpeakerId`, verification confidence, and room/node context.
5. **Streaming End-to-End for Low Latency**: LLM deltas, sentence-chunked TTS synthesis (`SentenceChunker`), Corona telemetry, and `/api/events` SSE snapshots stream asynchronously with `CancellationToken` barge-in.

---

## 3. System Topology (Implemented vs. Partial vs. Planned)

Green = Implemented (`>= 80%` or core runtime wired) | Amber = Partial / Prototype | Slate = Planned

```mermaid
flowchart TB
    subgraph Clients["UI & Client Gateways"]
        WebUI["Web Console (Python UI Prototype)"]
        DesktopUI["PySide6 Desktop UI (Python UI Prototype)"]
        CLI["Aiona CLI (Aiona.Console 85%)"]
        Satellite["Room Edge Satellites (Planned 0%)"]
    end

    subgraph Brain["Aiona Brain Service (.NET 10 NativeAOT)"]
        Gateway["ASP.NET Core API + SSE (/api/* 70%; SignalR Planned)"]
        Orch["Turn & Wakeword Orchestrator (AionaBrainEngine 75%)"]
        Router["Privacy LLM Router (RegistryLlmRouter 70%)"]
        Policy["Speaker Policy Gate (SpeakerToolPolicyEvaluator 85%)"]
        Memory["Cognitive Memory Engine (6 Tiers 80%)"]
        Tools["Tool Registry (Built-ins 65%; MCP SDK Planned)"]
        Scheduler["Inactivity Monitor & Wakeword Host (60%)"]
        Supervisor["Worker Supervisor (Wakeword live; STT/TTS/Spk Planned)"]
    end

    subgraph Workers["Local Audio, Archive & ML Workers (services/)"]
        Wake["Wakeword Worker (services/wakeword/worker.py 85%)"]
        Archive["Audio Archive (Matching-Only WAV+Meta 90%)"]
        Spk["Speaker ID Worker (Standalone Done; Brain IPC Planned)"]
        STT["STT Worker (Standalone Done; Brain IPC Planned)"]
        TTS["TTS Worker (Standalone Done; Brain InMemory Stub)"]
    end

    subgraph Backends["Local AI, Storage & External Bridges"]
        Ollama["Local Ollama HTTP Streaming (85%)"]
        CloudLLM["Cloud LLM Adapters (Planned 0%)"]
        Store["SQLite FTS5 + Cosine Store (80%; Encryption/Qdrant Planned)"]
        MCP["External MCP Servers (Planned 0%)"]
    end

    WebUI & DesktopUI -.->|"Legacy Python Engine (Migration Pending)"| Wake
    CLI --> Orch
    Gateway <--> Orch
    Satellite -.->|"POST /api/wakeword"| Gateway

    Wake -->|"JSON-Lines Detection"| Supervisor
    Supervisor --> Orch
    Wake -->|"On Match Only"| Archive
    Spk -.->|"Planned IPC"| Orch
    STT -.->|"Planned IPC"| Orch

    Orch -->|"Sentence Chunks"| TTS
    Orch <--> Memory
    Orch <--> Policy
    Orch <--> Router
    Orch <--> Tools
    Scheduler -->|"Wakeword & 60s Timeout"| Orch

    Router <--> Ollama
    Router -.->|"Blocked unless AllowCloudFallback"| CloudLLM
    Memory <--> Store
    Tools -.->|"Planned MCP SDK"| MCP

    classDef implemented fill:#14532d,stroke:#4ade80,color:#ecfdf5
    classDef partial fill:#78350f,stroke:#fbbf24,color:#fef3c7
    classDef planned fill:#1e293b,stroke:#94a3b8,color:#e2e8f0

    class CLI,Memory,Policy,Wake,Archive,Ollama implemented
    class WebUI,DesktopUI,Gateway,Orch,Router,Tools,Scheduler,Supervisor,Spk,STT,TTS,Store partial
    class Satellite,CloudLLM,MCP planned
```

---

## 4. Actual `.NET 10` Solution Structure (`src/Aiona.slnx`)

```text
Aiona/
├── src/
│   ├── Aiona.slnx               # Active .NET 10 solution
│   ├── Aiona.Core/              # [95%] Domain contracts, AI registry/Brain/Archive config, Serilog, PlatformInfo
│   ├── Aiona.Brain/             # [75%] AionaBrainEngine stateful FSM, wakeword handling, barge-in, prompt builder
│   ├── Aiona.Llm/               # [70%] RegistryLlmRouter, OllamaChatClient streaming, SentenceChunker
│   ├── Aiona.Memory/            # [80%] 6-tier memory abstractions, SQLite FTS5/vector stores, HybridRetriever, Consolidator
│   ├── Aiona.Tools/             # [65%] AionaToolRegistry, SpeakerToolPolicyEvaluator, 3 built-in tools, MCP contracts
│   ├── Aiona.Workers/           # [50%] Worker contracts, PythonWakewordWorker, WakewordAudioArchiveStore, InMemory stubs
│   ├── Aiona.Host/              # [70%] NativeAOT ASP.NET Core host, hosted wakeword/inactivity workers, REST+SSE API
│   ├── Aiona.Console/           # [85%] NativeAOT CLI binary `Aiona` (`doctor`, `registry`, `demo`)
│   └── Aiona.AppHost/           # [0% - Planned] .NET Aspire local orchestrator & OTel dashboard
├── tests/
│   └── Aiona.Tests/             # [Implemented] 22 passing xUnit tests (Brain, Memory, Tools, Registry, Wakeword, Archive, STT)
├── services/                    # Standalone Python ML/audio workers & prototyping UI
│   ├── wakeword/                # [90%] Training, CLI testing, `--worker` JSON-Lines IPC, `audio_archive.py`
│   ├── speaker/                 # [Implemented standalone] WeSpeaker enrollment & continuous identification
│   ├── tts/                     # [Implemented standalone] Piper + Chatterbox Multilingual V3 + Corona FFT
│   └── ui/                      # [Implemented prototype] Web + PySide6 Corona UI (`engine.py`, `stt.py`, `ollama_client.py`)
├── config/
│   ├── ai_registry.json         # [Implemented] Sanitized catalog of 13 providers, 145 models & 10 routing roles
│   ├── ui.json                  # [Implemented] Testing UI, audio pipeline & `audio_archive` config
│   ├── wakeword_training.json   # [Implemented] Global & multi-language wake-word training configuration
│   └── aiona.brain.json         # [Optional override] Unified Brain root config (falls back to ui.json/defaults)
└── docs/
    ├── ARCHITECTURE.md
    ├── MEMORY.md
    ├── TOOLING.md
    ├── PROTOCOLS.md
    └── FUTURE_IDEAS.md
```

---

## 5. Real-Time Conversation, Wakeword & Audio Archive Flow

```mermaid
sequenceDiagram
    autonumber
    participant Mic as Audio Input (16 kHz)
    participant Buffer as RAM Ring Buffer (2s)
    participant Wake as services/wakeword --worker
    participant Arch as Audio Archive (DEV=on, Prod=off)
    participant Host as Aiona.Host / WakewordHostedService
    participant Brain as AionaBrainEngine (.NET 10)
    participant Mem as Aiona.Memory (SQLite)
    participant LLM as OllamaChatClient
    participant UI as SSE /api/events

    Note over Mic,UI: Standby Mode (non-matching audio never touches disk)
    Mic->>Buffer: 80 ms PCM16 frame (in-memory only)
    Mic->>Wake: 80 ms PCM16 frame -> openWakeWord
    alt score >= threshold (Match Only)
        Buffer->>Arch: Flush pre-roll WAV + JSON metadata
        Wake->>Host: JSON line {"type":"wakeword_detected", ...}
        Host->>Brain: HandleWakewordAsync(modelId, phrase, score)
        Brain-->>UI: BrainStateSnapshot(mode=ActiveListening)
    end

    Note over Brain,LLM: Text turn via /api/chat or /api/wakeword trailingUtterance (STT/TTS IPC next)
    Brain->>Mem: RecallAsync(speaker, query, lang)
    Mem-->>Brain: Working + Episodes + Facts + Skills + Reminders
    Brain->>LLM: StreamAsync(systemPrompt + memory + toolNames)
    LLM-->>Brain: Token stream -> SentenceChunker -> TTS Worker
    Brain-->>UI: BrainStateSnapshot(mode=Speaking -> ActiveListening)
```

---

## 6. Phased Migration Roadmap

| Phase | Milestone | Concrete Deliverables | Status & Completion |
|---|---|---|---|
| **Phase 0** | Prototype & Edge ML Services | Python `wakeword` (train/test), `speaker` (`register`/`identify`), `tts` (Piper + Chatterbox V3), `ui` (Web + PySide6 Corona), DEV Audio Archive | **Done (100%)** |
| **Phase 1** | `.NET 10` Brain Core & Worker IPC | NativeAOT `Aiona.Core`, `Aiona.Brain`, `Aiona.Llm`, `Aiona.Workers`, `Aiona.Host`, `Aiona.Console` (**Done**); live `PythonWakewordWorker` + `WakewordAudioArchiveStore` (**Done**); live UDS/gRPC `SpeakerWorker`, `SttWorker`, `TtsWorker` + UI client switch (**Remaining**) | **In Progress (65%)** |
| **Phase 2** | 6-Tier Cognitive Memory | SQLite FTS5 + vector cosine stores, speaker privacy isolation, temporal fact superseding, `HybridMemoryRetriever`, Standby `SessionMemoryConsolidator` (**Done**); automatic `bge-m3` embeddings, periodic sleep-cycle LLM extraction, Markdown RAG & encryption (**Remaining**) | **In Progress (80%)** |
| **Phase 3** | Tooling, MCP & Proactive Engine | `AionaToolRegistry`, `SpeakerToolPolicyEvaluator` (Tier 0–3 + confirmation nonces), 3 built-in tools (**Done**); `AionaBrainEngine` tool-call execution loop, live `ModelContextProtocol` client host, async background task runner (**Remaining**) | **In Progress (45%)** |
| **Phase 4** | Production Polish & Edge Expansion | Streaming `SentenceChunker`, `CancellationToken` barge-in, 15 unit tests (**Done**); AEC voice barge-in, `Aiona.AppHost` Aspire orchestration, OTel tracing, earcons, multi-room satellites, eval suite (**Remaining**) | **Started (15%)** |
