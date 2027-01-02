# Aiona Target Architecture (.NET 10 Brain Coordinator)

> **"Aiona — The omnipresent intelligence that permeates and connects everything."**

> [!NOTE]
> **Implementation Snapshot (2027-01-02)**: **Overall `.NET 10` Target Architecture: ~80% Implemented** (`51/51` passing xUnit tests in `tests/Aiona.Tests`, full NativeAOT compilation verified for `Aiona.Console` and `Aiona.Host`). Core Brain FSM, 6-tier SQLite memory, Ollama streaming + `/api/tags` available model resolution, Speaker/Tool policy gates, headless Wakeword + Wakeword Speaker ID + Continuous VAD/STT worker, multilingual speaker registration & listing tools/workflow, OpenAI & Google Gemini (`Google.GenAI` SDK) STT handlers, end-to-end STT -> Ollama -> Python TTS (`PythonTtsWorker`), DEV Audio Archive, embedded `BANNER` resource, and canonical dark/light SVG branding are live; external MCP client transport, `.NET Aspire` AppHost, and UI client migration remain in progress.

This document tracks both the **target architecture** and **current implementation status** as Aiona evolves from the Python prototyping UI ([services/ui](../services/ui/engine.py)) into the **C# .NET 10 NativeAOT central coordinator ("Brain")** connected to local and cloud audio/ML workers, cognitive memory, an extensible tool/MCP ecosystem, and multi-surface UIs.

## Companion Documents

- [Memory Architecture](MEMORY.md) — 6-tier cognitive memory model, hybrid retrieval, privacy scoping, and consolidation lifecycle (`~80%`).
- [Tooling, MCP & Safety Model](TOOLING.md) — Tool taxonomy, Model Context Protocol (MCP) integration, speaker-gated authorization, and multilingual speaker registration (`~75%`).
- [Worker Protocols & Configuration](PROTOCOLS.md) — IPC/JSON-Lines/HTTP contracts between `.NET 10` Brain and Python/ONNX/cloud workers, continuous voice listening, Audio Archive, and `config/aiona.json` (`~70%`).
- [Future Capabilities & Eval Roadmap](FUTURE_IDEAS.md) — Voice barge-in with AEC, earcons, multi-room satellites, multimodal vision, and active wake-word learning (`~15%`).

---

## 1. Implementation Status & Progress Dashboard

```mermaid
xychart-beta
    title "Aiona Architecture Implementation Progress (%)"
    x-axis ["Core", "Console", "Memory", "Host", "Brain", "Tools", "Llm", "Workers", "AppHost"]
    y-axis "Completion (%)" 0 --> 100
    bar [95, 85, 80, 80, 75, 75, 70, 70, 0]
```

| Area / Project | Status | Progress | Implemented Today | Remaining Work |
|---|---|---|---|---|
| **[Aiona.Core](../src/Aiona.Core/Aiona.Core.csproj)** | Implemented | `█████████░` **95%** | Domain types (`BrainMode`, `BrainStateSnapshot`, `SpeakerIdentity`, `TurnContext`, `CoronaTelemetry`), `AiRegistryDocument` + AOT loader, `BrainOptions`, `AudioArchiveOptions` & `AionaEnvironment`, Serilog bootstrap, embedded `BANNER` resource ([AionaBanner](../src/Aiona.Core/Logging/AionaBanner.cs)), `PlatformEnvironmentInfo` (Win/Mac/Linux/RPi) | Optional key-vault / `Charon.Core` encryption wiring for sensitive host stores |
| **[Aiona.Console](../src/Aiona.Console/Aiona.Console.csproj)** | Implemented | `████████░░` **85%** | NativeAOT `Aiona` CLI (`doctor`, `registry`, `demo`) with embedded `BANNER` startup display, cross-platform diagnostic discovery | Interactive REPL, live audio test commands, eval runner CLI |
| **[Aiona.Memory](../src/Aiona.Memory/Aiona.Memory.csproj)** | Implemented (Core) | `████████░░` **80%** | All 6 tier stores (`Sensory`, `Working`, `SqliteEpisodic` w/ FTS5 + vector cosine & speaker isolation, `SqliteSemantic` w/ temporal superseding, `SqliteProcedural`, `SqliteProspective`), `HybridMemoryRetriever`, `SessionMemoryConsolidator` | Scheduled idle sleep-cycle compaction, LLM triple extraction, local Markdown/Obsidian RAG indexer, at-rest DB encryption |
| **[Aiona.Host](../src/Aiona.Host/Aiona.Host.csproj)** | Implemented (Core) | `█████████░` **90%** | NativeAOT ASP.NET Core minimal API, embedded `BANNER`, `WakewordActivationHostedService` (decoupled queued transcripts + TTS mic mute sync + barge-in), `BrainInactivityMonitorWorker` (w/ 10s countdown logging), `BrainVoiceTranscriptHandler`, `WorkerSupervisorHostedService`, endpoints (`/healthz`, `/api/state`, `/api/mode`, `/api/chat`, `/api/wakeword`, `/api/stt/transcribe`, `/api/stt/transcript`, `/api/speaker/register`, `/api/speaker/list`, `/api/speaker/reload`, `/api/audio-archive*`, `/api/ai-archive*`, `/api/barge-in`, `/api/tools`, `/api/workers`, `/api/registry`, `/api/memory/recall`, `/api/events` SSE), `config/aiona.json` override | SignalR hub, OpenTelemetry OTLP export, migrating Web & PySide6 UIs to target `Aiona.Host` |
| **[Aiona.Brain](../src/Aiona.Brain/Aiona.Brain.csproj)** | Implemented (Core) | `█████████░` **90%** | `AionaBrainEngine` FSM (`Standby`, `ActiveListening`, `Thinking`, `Speaking`, `Registering`), multi-round LLM `tool_calls` execution loop (`ChatToolCall` -> `IToolRegistry` -> spoken summary), wakeword stripping, speaker attribution, DE/EN detection, `StateStream` events, barge-in `CancellationToken` abort, inactivity standby timer, `SubmitVoiceTranscriptAsync` | Tier-2 spoken confirmation prompt state, audio-onset barge-in |
| **[Aiona.Tools](../src/Aiona.Tools/Aiona.Tools.csproj)** | Implemented (Core) | `████████░░` **85%** | `AionaToolRegistry` (relevance filter + normalized `.`/`_` alias resolution), `SpeakerToolPolicyEvaluator` (Tier 0–3 trust enforcement & bound confirmation nonces), 5 built-ins (`aiona.system.status`, `aiona.memory.forget_recent`, `aiona.memory.remind`, multilingual `aiona.speaker.register`, `aiona.speaker.list`), MCP schema records | Live `ModelContextProtocol` client host (`stdio`/`SSE`/HTTP), self-config & async `BackgroundTaskTool` built-ins |
| **[Aiona.Llm](../src/Aiona.Llm/Aiona.Llm.csproj)** | Implemented (Core) | `█████████░` **90%** | `RegistryLlmRouter` (local-only & privacy enforcement), `OllamaChatClient` `/api/chat` NDJSON streaming (`tools`, `tool_calls`, native `thinking`, `/api/tags`, `<think>` cleanup, `OllamaJsonContext`), `SentenceChunker` streaming splitter | Wiring `/api/embed` (`bge-m3`) automatically into Brain memory writes/recalls, pre-turn intent router (`router` profile), PII-redacted cloud chat adapters |
| **[Aiona.Workers](../src/Aiona.Workers/Aiona.Workers.csproj) + `services/*`** | Implemented (Core) | `█████████░` **90%** | Headless `services/wakeword/worker.py` (`PythonWakewordWorker`) w/ wakeword detection, speaker ID, continuous VAD + STT, `set_tts_active`, `reload_speakers`, headless `services/tts/worker.py` (`PythonTtsWorker`) w/ Piper & Chatterbox V3 + Corona FFT + TTS WAV archive + barge-in `stop`, `PythonSpeakerEnrollmentExecutor`, `WakewordAudioArchiveStore` (wakeword + utterances + TTS, DEV default `true`), `AiArchiveStore` (`turns` + `tts`, DEV default `true`), `OpenAiSttWorker`, `GeminiSttWorker` (`Google.GenAI` SDK), `PcmWavEncoder`, `CrossPlatformWorkerSupervisor`, `InMemory*` fallbacks | Optional UDS/gRPC transport swap for distributed edge nodes |
| **`Aiona.AppHost`** | Planned | `░░░░░░░░░░` **0%** | Architecture spec only | `.NET Aspire` AppHost project orchestrating Brain, Python workers, Ollama health checks, and telemetry dashboard |

---

## 2. Architectural Principles

1. **C# .NET 10 NativeAOT as the Control Plane ("Brain")**: Strongly typed state machines, `System.Threading.Channels` pipelines, dependency injection, registry-driven routing, memory management, tool policy enforcement, background consolidation/scheduling, and HTTP/SSE/SignalR gateways run natively in `.NET 10` (`PublishAot = true`, Serilog structured logging, embedded `BANNER` resource).
2. **Specialized Edge & Inference Workers**: Wake-word detection ([services/wakeword](../services/wakeword/worker.py)), speaker embeddings ([services/speaker](../services/speaker/identify.py)), local Whisper / cloud OpenAI & Gemini STT ([stt.py](../services/ui/stt.py), [OpenAiSttWorker](../src/Aiona.Workers/Runtime/OpenAiSttWorker.cs), [GeminiSttWorker](../src/Aiona.Workers/Runtime/GeminiSttWorker.cs)), and Piper / Chatterbox V3 TTS ([services/tts](../services/tts/speak.py)) stay isolated behind narrow AOT-safe contracts.
3. **Local-First & Privacy-by-Design**: All core sensing, memory, and primary reasoning run locally (`Ollama` + SQLite + ONNX). Optional cloud STT/LLM models (`OpenAiSttWorker`, `GeminiSttWorker`) or privileged tools sit behind explicit privacy/policy gates (`AllowCloudFallback`, `RegistryLlmRouter`, `SpeakerToolPolicyEvaluator`), with runtime credentials read exclusively from environment variables.
4. **Speaker-Aware Continuity**: Every utterance, memory record, and tool permission carries `SpeakerId`, verification confidence, and room/node context.
5. **Streaming End-to-End for Low Latency**: LLM deltas, sentence-chunked TTS synthesis (`SentenceChunker`), Corona telemetry, and `/api/events` SSE snapshots stream asynchronously with `CancellationToken` barge-in.

---

## 3. System Topology (Implemented vs. Partial vs. Planned)

Green = Implemented (`>= 80%` or core runtime wired) | Amber = Partial / Prototype | Slate = Planned

```mermaid
flowchart TB
    subgraph Clients["UI, Branding & Client Gateways"]
        WebUI["Web Console (Python Prototype + SVG Logo/Gold Corona)"]
        DesktopUI["PySide6 Desktop UI (Python Prototype + SVG Icon/Gold Corona)"]
        CLI["Aiona CLI (Aiona.Console 85% + Embedded BANNER)"]
        Satellite["Room Edge Satellites (Planned 0%)"]
    end

    subgraph Brain["Aiona Brain Service (.NET 10 NativeAOT)"]
        Gateway["ASP.NET Core API + SSE (/api/* 85%; SignalR Planned)"]
        Orch["Turn & Wakeword Orchestrator (AionaBrainEngine 80%)"]
        Transcript["Voice Transcript Handler (Tools + Brain STT->Ollama->TTS)"]
        Router["Privacy LLM Router + Ollama Model Discovery (80%)"]
        Policy["Speaker Policy Gate (SpeakerToolPolicyEvaluator 85%)"]
        Memory["Cognitive Memory Engine (6 Tiers 80%)"]
        Tools["Tool Registry (5 Built-ins 75%; MCP SDK Planned)"]
        Scheduler["Inactivity Monitor (10s Log) & Wakeword Host (85%)"]
        Supervisor["Worker Supervisor (Wakeword/VAD/STT/Enroll/TTS Live)"]
    end

    subgraph Workers["Local Audio, Archive & Cloud STT Workers"]
        Wake["Wakeword + Wakeword Speaker ID (services/wakeword/worker.py 90%)"]
        Archive["Audio Archive (Matches + Utterances WAV+Meta 95%)"]
        Spk["Speaker Enrollment (register.py + reload_speakers 85%)"]
        STT["STT Workers (Whisper ONNX, OpenAI REST, Google.GenAI SDK 85%)"]
        TTS["TTS Worker (services/tts/worker.py + PythonTtsWorker 85%)"]
    end

    subgraph Backends["Local AI, Storage & External Bridges"]
        Ollama["Local Ollama HTTP Streaming (85%)"]
        CloudAPI["OpenAI & Google Gemini Cloud APIs (STT Live; Chat Planned)"]
        Store["SQLite FTS5 + Cosine Store (80%; Encryption/Qdrant Planned)"]
        MCP["External MCP Servers (Planned 0%)"]
    end

    WebUI & DesktopUI -.->|"Legacy Python Engine (Migration Pending)"| Wake
    CLI --> Orch
    Gateway <--> Orch
    Satellite -.->|"POST /api/wakeword"| Gateway

    Wake -->|"JSON-Lines Wakeword + STT Events"| Supervisor
    Supervisor --> Orch
    Supervisor --> Transcript
    Transcript --> Tools
    Gateway -->|"POST /api/stt/transcribe"| STT
    Gateway -->|"POST /api/speaker/register"| Tools
    Tools --> Spk
    Wake -->|"On Match / Utterance"| Archive

    Orch -->|"Sentence Chunks"| TTS
    Orch <--> Memory
    Orch <--> Policy
    Orch <--> Router
    Orch <--> Tools
    Scheduler -->|"Wakeword & 60s Timeout"| Orch

    Router <--> Ollama
    STT -.->|"Gated by AllowCloudFallback"| CloudAPI
    Router -.->|"Blocked unless AllowCloudFallback"| CloudAPI
    Memory <--> Store
    Tools -.->|"Planned MCP SDK"| MCP

    classDef implemented fill:#14532d,stroke:#4ade80,color:#ecfdf5
    classDef partial fill:#78350f,stroke:#fbbf24,color:#fef3c7
    classDef planned fill:#1e293b,stroke:#94a3b8,color:#e2e8f0

    class CLI,Memory,Policy,Gateway,Wake,Archive,Spk,STT,TTS,Ollama,Router,Scheduler,Transcript,Orch,Supervisor implemented
    class WebUI,DesktopUI,Tools,Store,CloudAPI partial
    class Satellite,MCP planned
```

---

## 4. Actual `.NET 10` Solution Structure (`src/Aiona.slnx`)

```text
Aiona/
├── BANNER                       # Minimal ASCII banner embedded into Aiona.Core + shell activation
├── src/
│   ├── Aiona.slnx               # Active .NET 10 solution
│   ├── Aiona.Core/              # [95%] Domain contracts, AI registry/Brain/Archive config, Serilog, AionaBanner, PlatformInfo
│   ├── Aiona.Brain/             # [75%] AionaBrainEngine stateful FSM, wakeword/transcript handling, barge-in, prompt builder
│   ├── Aiona.Llm/               # [70%] RegistryLlmRouter, OllamaChatClient streaming, SentenceChunker
│   ├── Aiona.Memory/            # [80%] 6-tier memory abstractions, SQLite FTS5/vector stores, HybridRetriever, Consolidator
│   ├── Aiona.Tools/             # [75%] AionaToolRegistry, SpeakerToolPolicyEvaluator, 4 built-in tools (incl. RegisterSpeakerTool), MCP contracts
│   ├── Aiona.Workers/           # [70%] PythonWakewordWorker, OpenAiSttWorker, GeminiSttWorker (Google.GenAI SDK), PcmWavEncoder, PythonSpeakerEnrollmentExecutor, WakewordAudioArchiveStore, InMemoryTtsWorker
│   ├── Aiona.Host/              # [80%] NativeAOT ASP.NET Core host, hosted wakeword/inactivity/transcript workers, REST+SSE API
│   ├── Aiona.Console/           # [85%] NativeAOT CLI binary `Aiona` (`doctor`, `registry`, `demo`)
│   └── Aiona.AppHost/           # [0% - Planned] .NET Aspire local orchestrator & OTel dashboard
├── tests/
│   └── Aiona.Tests/             # [Implemented] 51 passing xUnit tests (Banner, Brain, Memory, Tools, Registry, Wakeword, Archive, Continuous Voice, OpenAI & Gemini STT, Ollama Selection, Speaker Registration & Listing)
├── services/                    # Standalone Python ML/audio workers & prototyping UI
│   ├── wakeword/                # [90%] Training, CLI testing, `--worker` JSON-Lines IPC (Wakeword + Speaker ID + VAD/STT), `audio_archive.py`
│   ├── speaker/                 # [Implemented] WeSpeaker enrollment (`--json` / `--speaker-id`) & continuous identification
│   ├── tts/                     # [Implemented standalone] Piper + Chatterbox Multilingual V3 + Corona FFT
│   └── ui/                      # [Implemented prototype] Branded Web + PySide6 Corona UI (`engine.py`, `stt.py` w/ Whisper/OpenAI/Gemini, gold corona)
├── assets/
│   └── branding/                # [Implemented] Canonical light/dark SVGs (`logo*.svg`, `banner*.svg`, `favicon.svg`) + `options/index.html` comparator
├── config/
│   ├── ai_registry.json         # [Implemented] Sanitized catalog of 13 providers, 152 models (incl. OpenAI & Gemini STT) & 10 routing roles
│   ├── ui.json                  # [Implemented] Testing UI, audio pipeline & `audio_archive` config
│   ├── wakeword_training.json   # [Implemented] Global & multi-language wake-word training configuration
│   └── aiona.json               # [Optional override] Unified Brain root config (falls back to ui.json/defaults)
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
    participant Host as Aiona.Host (Wakeword + Monitor + Handler)
    participant STT as SttWorker (Whisper / OpenAI / Gemini)
    participant Brain as AionaBrainEngine (.NET 10)
    participant Mem as Aiona.Memory (SQLite)
    participant LLM as OllamaChatClient
    participant UI as SSE /api/events

    Note over Mic,UI: Standby Mode (non-matching audio never touches disk)
    Mic->>Buffer: 80 ms PCM16 frame (in-memory only)
    Mic->>Wake: 80 ms PCM16 frame -> openWakeWord
    alt score >= threshold (Match Only)
        Buffer->>Arch: Flush wakeword pre-roll WAV + Speaker ID + JSON metadata
        Wake->>Host: JSON line {"type":"wakeword_detected", speaker, ...}
        Host->>Brain: HandleWakewordAsync(modelId, phrase, score, speaker)
        Brain-->>UI: BrainStateSnapshot(mode=ActiveListening)
    end

    Note over Mic,STT: Continuous Post-Wakeword Listening (VAD + 60s Inactivity Countdown Logged Every 10s)
    Mic->>Wake: Speech utterance detected by Silero VAD
    Wake->>STT: Transcribe utterance (local Whisper / OpenAI / Gemini)
    STT-->>Wake: Text + detected language
    Wake->>Arch: Persist utterance WAV + metadata (if enabled)
    Wake->>Host: JSON line {"type":"transcript_received", text, language, speaker}
    Host->>Brain: BrainVoiceTranscriptHandler -> SubmitVoiceTranscriptAsync
    Brain->>Mem: RecallAsync(speaker, query, lang)
    Mem-->>Brain: Working + Episodes + Facts + Skills + Reminders
    Brain->>LLM: StreamAsync(systemPrompt + memory + LlmToolDefinition[])
    LLM-->>Brain: Optional tool_calls -> IToolRegistry -> Tool result round-trip -> SentenceChunker -> TTS Worker
    Brain-->>UI: BrainStateSnapshot(mode=Speaking -> ActiveListening -> Standby on 60s timeout)
```

---

## 6. Phased Migration Roadmap

| Phase | Milestone | Concrete Deliverables | Status & Completion |
|---|---|---|---|
| **Phase 0** | Prototype & Edge ML Services | Python `wakeword` (train/test), `speaker` (`register`/`identify`), `tts` (Piper + Chatterbox V3), `ui` (Branded Web + PySide6 Gold Corona, Whisper/OpenAI/Gemini STT), canonical SVG branding & options comparator, DEV Audio Archive | **Done (100%)** |
| **Phase 1** | `.NET 10` Brain Core & Worker IPC | NativeAOT `Aiona.Core` (embedded `BANNER`), `Aiona.Brain`, `Aiona.Llm`, `Aiona.Workers`, `Aiona.Host`, `Aiona.Console` (**Done**); live `PythonWakewordWorker` (wakeword + speaker ID + continuous VAD/STT + `set_tts_active`), `OpenAiSttWorker`, `GeminiSttWorker` (`Google.GenAI` SDK), `PythonTtsWorker`, `WakewordAudioArchiveStore` (wakeword + utterances + TTS), `AiArchiveStore` (**Done**); UI client switch to `Aiona.Host` (**Remaining**) | **In Progress (90%)** |
| **Phase 2** | 6-Tier Cognitive Memory | SQLite FTS5 + vector cosine stores, speaker privacy isolation, temporal fact superseding, `HybridMemoryRetriever`, Standby `SessionMemoryConsolidator` (**Done**); automatic `bge-m3` embeddings, periodic sleep-cycle LLM extraction, Markdown RAG & encryption (**Remaining**) | **In Progress (80%)** |
| **Phase 3** | Tooling, MCP & Proactive Engine | `AionaToolRegistry`, `SpeakerToolPolicyEvaluator` (Tier 0–3 + confirmation nonces), 5 built-ins incl. multilingual `RegisterSpeakerTool` & `ListSpeakersTool`, `AionaBrainEngine` multi-round LLM `tool_calls` execution loop (**Done**); live `ModelContextProtocol` client host, async background task runner (**Remaining**) | **In Progress (80%)** |
| **Phase 4** | Production Polish & Edge Expansion | Streaming `SentenceChunker`, `CancellationToken` barge-in, 10s inactivity countdown logs, `51/51` passing unit tests (**Done**); AEC voice barge-in, `Aiona.AppHost` Aspire orchestration, OTel tracing, earcons, multi-room satellites, eval suite (**Remaining**) | **Started (30%)** |
