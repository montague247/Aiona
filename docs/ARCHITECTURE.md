# Aiona Target Architecture (.NET 10 Brain Coordinator)

> **"Aiona — The omnipresent intelligence that permeates and connects everything."**

This document defines the **target architecture** for Aiona, evolving the current Python prototyping UI ([services/ui](file:///Users/vwkvvt8/Projects/Aiona/services/ui/engine.py)) into a **C# .NET 10 central coordinator ("Brain")** connected to specialized local audio/ML inference workers, cognitive memory stores, an extensible tool/MCP ecosystem, and multi-surface UI clients.

## Companion Documents

- [Memory Architecture](MEMORY.md) — 6-tier cognitive memory model, hybrid retrieval, privacy scoping, and consolidation lifecycle.
- [Tooling, MCP & Safety Model](TOOLING.md) — Tool taxonomy, Model Context Protocol (MCP) integration, speaker-gated authorization, and async execution.
- [Worker Protocols & Configuration](PROTOCOLS.md) — IPC/gRPC contracts between `.NET 10` Brain and Python/ONNX workers, streaming audio, and observability.
- [Future Capabilities & Eval Roadmap](FUTURE_IDEAS.md) — Voice barge-in, earcons, multi-room satellites, multimodal vision, and active wake-word learning.

---

## 1. Architectural Principles

1. **C# .NET 10 as the Control Plane ("Brain")**: Strongly typed state machines, `System.Threading.Channels` pipelines, dependency injection, `Microsoft.Extensions.AI` routing, memory management, tool policy enforcement, background consolidation/scheduling, and SignalR/HTTP gateways belong in `.NET 10`.
2. **Specialized Edge & Inference Workers**: Keep wake-word detection ([services/wakeword](file:///Users/vwkvvt8/Projects/Aiona/services/wakeword/test_model.py)), speaker embeddings ([services/speaker](file:///Users/vwkvvt8/Projects/Aiona/services/speaker/identify.py)), Whisper STT ([stt.py](file:///Users/vwkvvt8/Projects/Aiona/services/ui/stt.py)), and Piper / Chatterbox V3 TTS ([services/tts](file:///Users/vwkvvt8/Projects/Aiona/services/tts/speak.py)) isolated as dedicated local workers (Python/ONNX or native ONNX Runtime) behind narrow, versioned contracts.
3. **Local-First & Privacy-by-Design**: All core sensing, memory, and primary reasoning run locally on the host (e.g., Apple Silicon Mac via MPS/ONNX + local Ollama). Optional cloud models or external tools sit behind explicit speaker-verified policy gates and PII redaction.
4. **Speaker-Aware Continuity**: Every utterance, memory record, and tool permission carries `SpeakerId`, verification confidence, and room/node context.
5. **Streaming End-to-End for Low Latency**: Audio frames, ASR partial text, LLM tokens, sentence-chunked TTS playback, and Corona visualization telemetry flow concurrently via `IAsyncEnumerable<T>` / Channels with end-to-end `CancellationToken` support for instant barge-in.

---

## 2. High-Level System Topology

```mermaid
flowchart TB
    subgraph Clients["UI & Client Gateways"]
        WebUI["Web Console (Next.js / HTML+SSE)"]
        DesktopUI["Desktop UI (PySide6 / Avalonia / MAUI)"]
        Satellite["Room Edge Satellites (Mic + Speaker)"]
        CLI["Aiona CLI / Terminal"]
    end

    subgraph Brain["Aiona Brain Service (.NET 10 / src/)"]
        Gateway["ASP.NET Core API + SignalR + SSE Gateway"]
        Orch["Turn & Session Orchestrator (State Machine + Barge-In)"]
        Router["LLM Router (Microsoft.Extensions.AI)"]
        Policy["Speaker Policy & Confirmation Gate"]
        Memory["Cognitive Memory Engine (6 Tiers)"]
        Tools["Tool Registry + MCP Host + Sandbox"]
        Scheduler["Proactive Scheduler & Background Jobs"]
        Supervisor["Worker Process Supervisor + Health + OTel"]
    end

    subgraph Workers["Local Audio & ML Workers (services/)"]
        AudioIn["Audio Ingest + AEC + Silero VAD"]
        Wake["Wakeword Worker (openWakeWord / aiona.onnx)"]
        Spk["Speaker ID Worker (WeSpeaker ResNet34)"]
        STT["STT Worker (sherpa-onnx Whisper)"]
        TTS["TTS Worker (Piper + Chatterbox Multilingual V3)"]
    end

    subgraph Backends["Local AI, Data & External Bridges"]
        Ollama["Local Ollama / llama.cpp Runtime"]
        CloudLLM["Optional Cloud LLM (Redacted / Gated)"]
        Store["SQLite (FTS5 + Vector) / Qdrant + Encrypted Vault"]
        MCP["MCP Servers (Home Assistant, Calendar, Git, Notes, Browser)"]
    end

    Clients <-->|"SignalR / WebSocket / HTTP+SSE"| Gateway
    Gateway <--> Orch

    AudioIn -->|"16kHz PCM + VAD"| Wake
    AudioIn -->|"16kHz Speech Segments"| Spk
    AudioIn -->|"Active Speech"| STT

    Wake -->|"WakewordDetected"| Orch
    Spk -->|"SpeakerIdentified / Enrollment"| Orch
    STT -->|"Transcript + Language"| Orch

    Orch -->|"Streaming Sentence Chunks"| TTS
    TTS -->|"Audio Out + Corona FFT Bands"| Gateway
    TTS -->|"Play Audio / Feedback"| AudioIn

    Orch <--> Memory
    Orch <--> Policy
    Orch <--> Router
    Orch <--> Tools
    Scheduler -->|"Proactive Triggers / Consolidation"| Orch
    Scheduler -->|"Maintenance / Sleep Cycle"| Memory

    Router <--> Ollama
    Router -.->|"Policy-Approved Only"| CloudLLM
    Memory <--> Store
    Tools <--> MCP
    Supervisor -.->|"Lifecycle + Health"| Workers
```

---

## 3. Target `.NET 10` Solution Structure (`src/Aiona.slnx`)

Expanding the existing [src/Aiona.Core](file:///Users/vwkvvt8/Projects/Aiona/src/Aiona.Core/Aiona.Core.csproj) and [src/Aiona.Console](file:///Users/vwkvvt8/Projects/Aiona/src/Aiona.Console/Aiona.Console.csproj) setup (preserving [Directory.Build.props](file:///Users/vwkvvt8/Projects/Aiona/Directory.Build.props) + Nerdbank.GitVersioning):

```text
Aiona/
├── src/
│   ├── Aiona.slnx
│   ├── Aiona.Core/              # Shared domain records, IDs, audio/turn contracts, language & policy types
│   ├── Aiona.Brain/             # Session FSM, turn pipeline, barge-in, prompt builder, proactive loop
│   ├── Aiona.Llm/               # Microsoft.Extensions.AI adapters (Ollama, structured JSON, multi-model routing)
│   ├── Aiona.Memory/            # 6-tier memory interfaces, hybrid search, consolidation & Charon encryption
│   ├── Aiona.Tools/             # Tool registry, MCP client host, sandboxing, speaker confirmation policies
│   ├── Aiona.Workers/           # gRPC / UDS / HTTP clients + managed subprocess supervisor for services/*
│   ├── Aiona.Host/              # ASP.NET Core .NET 10 host (REST API, SignalR/SSE, OpenTelemetry, static web)
│   ├── Aiona.AppHost/           # .NET Aspire orchestrator (Brain + Workers + Ollama + optional Qdrant/OTel)
│   └── Aiona.Console/           # Headless CLI, doctor diagnostics, eval harness, interactive REPL (`Aiona`)
├── tests/
│   ├── Aiona.Core.Tests/
│   ├── Aiona.Brain.Tests/       # Deterministic FSM, barge-in, and language-lock tests
│   ├── Aiona.Memory.Tests/      # Hybrid retrieval, decay, conflict resolution, isolation tests
│   └── Aiona.Tools.Tests/       # Policy gates, schema validation, mocked MCP tool tests
├── services/                    # Existing Python ML/audio workers (gradually decoupled via worker protocol)
│   ├── wakeword/
│   ├── speaker/
│   ├── tts/
│   └── ui/                      # Prototyping UI (bridges to Aiona.Host during migration)
├── config/
│   ├── ai_registry.json         # Sanitized catalog of AI providers, models, capabilities & roles
│   ├── aiona.brain.json         # Unified Brain config (session, routing, memory, tools, policies, workers)
│   ├── ui.json                  # Testing UI & audio pipeline configuration
│   └── wakeword_training.json   # Wake-word training pipeline configuration
└── docs/
    ├── ARCHITECTURE.md
    ├── MEMORY.md
    ├── TOOLING.md
    ├── PROTOCOLS.md
    └── FUTURE_IDEAS.md
```

### Library Responsibility Matrix

| Project | Responsibility | Key Dependencies / Patterns |
|---|---|---|
| `Aiona.Core` | Immutable domain types (`TurnContext`, `SpeakerIdentity`, `MemoryRecord`, `CoronaTelemetry`, `Result<T>`), time/language primitives | Pure `.NET 10` BCL, packable NuGet library |
| `Aiona.Brain` | Reactive FSM (`Standby`, `ActiveListening`, `Thinking`, `Speaking`, `Registering`), turn queue, `CancellationToken` barge-in, prompt assembly, inactivity timer | `System.Threading.Channels`, `Microsoft.Extensions.Hosting` |
| `Aiona.Llm` | Unified `IChatClient` pipeline: fast intent router, primary reasoning LLM (`Ollama`), translator guardrail, structured output parsing, embedding client | `Microsoft.Extensions.AI`, `OllamaSharp` / HTTP streaming |
| `Aiona.Memory` | Sensory buffer, working memory, episodic timeline, semantic knowledge graph, procedural skills, prospective intentions, hybrid search & sleep consolidation | `Microsoft.Data.Sqlite` (`FTS5`, `sqlite-vec`), `Microsoft.Extensions.VectorData`, optional `Charon.Core` encryption |
| `Aiona.Tools` | Typed `[AionaTool]` discovery, external MCP server connections, risk-tier policy evaluator, voice confirmation flow, OS/FS/Web sandboxes | `ModelContextProtocol` C# SDK, JSON Schema generation |
| `Aiona.Workers` | Process supervisor (venv-aware), health/heartbeat monitor, streaming adapters to `wakeword`, `speaker`, `stt`, `tts` (local UDS/gRPC or HTTP/WS) | `Grpc.Net.Client`, `System.Net.WebSockets`, `System.Diagnostics.Process` |
| `Aiona.Host` | Minimal API + SignalR hub + legacy `/api/state` & `/api/events` compatibility for current Web & PySide6 UIs + OpenTelemetry exporter | `Microsoft.AspNetCore.App`, `OpenTelemetry` |
| `Aiona.AppHost` | Local one-command developer orchestration (`Brain` + Python workers + Ollama health + Aspire Dashboard for traces/logs/metrics) | `.NET Aspire` |

---

## 4. Real-Time Conversation & Barge-In Flow

```mermaid
sequenceDiagram
    autonumber
    participant Mic as Audio Edge + VAD
    participant Wake as Wakeword Worker
    participant Spk as Speaker ID Worker
    participant STT as STT Worker
    participant Brain as Aiona.Brain (.NET 10)
    participant Mem as Aiona.Memory
    participant LLM as Aiona.Llm (Ollama)
    participant Tool as Aiona.Tools / MCP
    participant TTS as TTS Worker (Chatterbox/Piper)
    participant UI as Web / PySide6 Clients

    Note over Mic,UI: Standby Mode (STT paused, zero unnecessary compute)
    Mic->>Wake: 80ms PCM frames (16 kHz)
    Wake->>Brain: WakewordDetected("aiona", score=0.92, node="desk")
    Brain->>UI: State(mode=active, phase=listening)

    Mic->>Spk: Continuous speech window (3s sliding)
    Spk-->>Brain: SpeakerIdentified("Dirk", score=0.81, verified=true)
    Mic->>STT: Utterance segment (post-wake speech only)
    STT-->>Brain: Transcript("Wie wird das Wetter morgen?", lang="de", conf=0.94)

    Brain->>Mem: Recall(speaker="Dirk", query, topK=8, lang="de")
    Mem-->>Brain: WorkingContext + RelevantEpisodes + Preferences + LocationFact

    Brain->>LLM: StreamChat(systemPrompt + speaker + memory + tools)
    alt Model requests tool call
        LLM-->>Brain: ToolCall("weather.forecast", {city: "Frankfurt", days: 1})
        Brain->>Tool: ExecuteWithPolicy(tier=ReadOnly, speaker="Dirk")
        Tool-->>Brain: ToolResult({tempC: 8, condition: "bewölkt"})
        Brain->>LLM: ContinueStream(toolResult)
    end

    loop Sentence-by-sentence streaming
        LLM-->>Brain: Delta tokens -> Complete sentence buffer
        Brain->>TTS: SpeakSentence(text, lang="de", voiceSpec, turnCts.Token)
        TTS-->>UI: CoronaTelemetry(level, fftBands[24])
    end

    opt Barge-In (User speaks during TTS playback)
        Mic->>Wake: Speech onset / "Aiona Stop"
        Brain->>Brain: turnCts.Cancel()
        Brain->>TTS: CancelPlayback()
        Brain->>UI: State(phase=listening)
    end

    Brain->>Mem: AsyncEnqueue(UpdateWorkingMemory, ExtractEpisodeIfSignificant)
```

### Critical Runtime Guarantees
1. **Language Consistency**: The Brain records `detected_lang` from the user utterance (using Whisper language + lexical tie-breakers, already prototyped in [engine.py](file:///Users/vwkvvt8/Projects/Aiona/services/ui/engine.py)) and enforces matching output language + language-appropriate TTS backend (`Piper` / `Chatterbox`).
2. **Wakeword Stripping**: Wake phrases (`"Hey Aiona ..."`) are stripped cleanly before entering Working Memory or LLM prompts.
3. **Sub-Second First-Audio Target**: LLM streaming splits outputs at sentence boundaries (`. ! ? :`) so sentence 1 starts synthesizing in `TTS Worker` while sentences 2+ are still generating.
4. **Inactivity Timeout**: Configurable via `session.inactivity_timeout_seconds` (currently `60s`), cleanly pausing STT and resetting active turn buffers on return to `Standby`.

---

## 5. Multi-Model LLM Routing (`Aiona.Llm`)

Instead of binding every task to a single heavy model, `Aiona.Llm` exposes specialized logical roles backed by local Ollama models (and optional gated cloud endpoints):

| Logical Role | Example Local Model | Purpose | Latency Budget |
|---|---|---|---|
| **Router / Fast Classifier** | Small 1B–4B (`qwen3:4b`, `llama3.2:3b`) | Intent classification, barge-in classification (`stop` vs. `aside`), quick memory query rewrite | `< 150 ms` |
| **Conversational / Tool Brain** | Mid/Large (`gpt-oss:20b`, `qwen3:14b`) | Primary dialogue, German/English fluency, structured tool calling | `< 1.5 s` first sentence |
| **Background Consolidator** | Local 7B–20B (async in Standby) | Episodic summarization, semantic triple extraction, conflict resolution, prompt compression | Offline / async |
| **Embeddings Model** | `nomic-embed-text` / `bge-m3` | Multilingual (DE/EN) dense vectors for Episodic, Semantic, and RAG retrieval | `< 30 ms` per query |
| **Vision Model (Future)** | `qwen2.5vl` / `llava` | On-demand camera/screenshot analysis via multimodal tool | On demand |

---

## 6. Security, Identity & Charon Alignment

Voice is both a convenient interface and an impersonation surface. Aiona applies defense-in-depth:

1. **Speaker Trust Levels** (mapped from `WeSpeaker` embedding score & margin):
   - `Guest / Unknown`: Can interact with general queries and Tier-0 read-only tools. Cannot read private memories or write long-term personal facts.
   - `Verified Speaker`: Unlocks speaker-scoped memory namespaces (`speaker_id`), personalized defaults, and Tier-1 actions.
   - `Step-Up Verified`: Sensitive Tier-2 mutations (email/messaging, host shell, memory wipe, door/security hardware) require spoken confirmation (e.g., *"Confirm: delete all memories from today?"*) or UI approval.
2. **Encryption at Rest**: Sensitive memory databases (`episodic`, `semantic`, `profiles.json`) and stored speaker embeddings/WAVs can use key-managed envelope encryption (aligning with existing cryptography & hosting patterns in the `Charon` submodule).
3. **Outbound Privacy Filter**: If a cloud LLM fallback or external web tool is ever enabled, a pre-flight redaction step strips local file paths, credentials, speaker names, and private memory blocks unless explicitly permitted.

---

## 7. Phased Migration Roadmap

Moving cleanly from the working Python prototype to the full `.NET 10` Brain without breaking daily usability:

| Phase | Milestone | Concrete Deliverables | Status |
|---|---|---|---|
| **Phase 0** | Prototype & Edge ML Services | Python `wakeword`, `speaker`, `tts` (Piper + Chatterbox V3), `ui` (Web + PySide6 Corona), config persistence | **Done** |
| **Phase 1** | Decoupled Workers + `.NET 10` Brain Core | Add headless worker mode (`--serve-ipc`) to `services/*`; implement `Aiona.Workers`, `Aiona.Llm`, `Aiona.Brain` FSM, and `Aiona.Host` exposing existing `/api/*` & SSE routes | Planned |
| **Phase 2** | 6-Tier Cognitive Memory | Implement `Aiona.Memory` (`SQLite` + `FTS5` + vector store), per-speaker privacy scopes, hybrid RRF search, and standby consolidation worker | Planned |
| **Phase 3** | Tooling, MCP & Proactive Engine | Implement `Aiona.Tools` (`[AionaTool]`, `ModelContextProtocol` client, risk-tier policies), reminders/cron intentions, and async background job runner | Planned |
| **Phase 4** | Production Polish & Edge Expansion | Voice barge-in with AEC, sentence-streaming TTS, earcons, multi-room satellites, Aspire deployment, and voice pipeline evaluation suite | Planned |
