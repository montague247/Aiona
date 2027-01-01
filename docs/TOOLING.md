# Aiona Tooling, MCP & Safety Architecture (`Aiona.Tools`)

For Aiona to act as the **"brain that connects everything"**, local LLMs must reliably invoke tools across host services, personal knowledge, smart home hardware, developer workflows, and external MCP servers — safely gated by speaker identity and voice UX constraints.

---

## 1. Tool Execution Architecture

```mermaid
flowchart LR
    LLM["Aiona.Llm Tool Call Request"] --> Registry["Unified Tool Registry"]
    Registry --> Builtin["Native .NET Tools ([AionaTool])"]
    Registry --> McpHost["MCP Client Host (ModelContextProtocol SDK)"]
    Registry --> Internal["Brain Self-Control Tools"]

    Builtin & McpHost & Internal --> Policy["Policy & Risk Gate (Speaker Trust + Tier Check)"]
    Policy -->|"Tier 0/1 Allowed"| Exec["Sandboxed Executor (Timeout + Audit Log)"]
    Policy -->|"Tier 2 Mutating"| Confirm["Voice / UI Confirmation Prompt"]
    Confirm -->|"User Confirmed"| Exec
    Confirm -->|"Denied / Timeout"| Abort["Safe Abort Notice"]
    Exec --> Formatter["TTS-Safe Result Summarizer"]
```

---

## 2. Core Tool Categories

### A. Brain Self-Configuration & Pipeline Tools
Allow users to adjust Aiona naturally by voice without opening Settings:
- `aiona.set_tts_voice` / `aiona.set_tts_speed` / `aiona.set_chatterbox_preset` — *"Sprich ab jetzt etwas schneller"* or *"Nutze für Deutsch Amy als Referenz"*.
- `aiona.standby` / `aiona.set_timeout` — *"Geh in den Standby"* / *"Bleib heute 5 Minuten wach"*.
- `aiona.memory.recall` / `aiona.memory.forget_recent` — Inspect or wipe personal memories on command.
- `aiona.speaker.list` / `aiona.speaker.start_registration` — Trigger guided enrollment from voice or UI.
- `aiona.diagnostics.status` — Report Ollama health, active models, memory count, mic/speaker node state.

### B. Personal Productivity & Knowledge (Local-First)
- **Timers, Alarms & Prospective Reminders**: Native `.NET` scheduler persisting across restarts (`prospective` memory tier).
- **Local RAG / Notes (`Obsidian` / `Markdown`)**: Incremental file watcher indexing `~/Notes` or project workspaces into `Aiona.Memory` semantic chunks.
- **Calendar, Tasks & Mail** (via MCP or CalDAV/IMAP adapters): Morning briefings, schedule conflict checks, task capture (`"Add milk to shopping list"`).

### C. Model Context Protocol (MCP) Host
`Aiona.Tools` embeds a native **C# MCP Client Host** (`stdio`, `SSE`, and `Streamable HTTP` transports):
- Any existing MCP server (GitHub, Atlassian/TWG, Home Assistant, Postgres, Playwright Browser, Filesystem, Notion) plugs straight into `config/aiona.brain.json` under `tools.mcpServers`.
- **Dynamic Tool Filtering**: Because smaller local Ollama models (`4B–20B`) degrade when flooded with 80+ tool schemas, `Aiona.Tools` uses **two-stage tool selection**:
  1. Fast embedding/keyword match selects the top `8–12` relevant tool schemas for the current utterance.
  2. Only those schemas are injected into the LLM tool-calling context.

### D. Smart Home, Media & Distributed Audio
- **Home Assistant / MQTT Bridge**: Room-aware entity resolution (*"Turn off the light"* automatically resolves `"light.office"` based on the satellite node `room="office"` that heard the wake word!).
- **Media Control**: Play/pause/skip/volume ducking (automatically lowers background music volume when wake word fires!).

### E. Developer & Background Automation Runner
- **Non-Blocking Async Tasks**: Long tasks (running tests, `train_model.py`, repo analysis, web research) launch via `BackgroundTaskTool` returning an immediate `taskId`. Aiona replies naturally (*"I started the wakeword training job; I'll let you know when it finishes"*) and announces completion proactively via `Prospective Memory` + TTS.

### F. Web & Real-Time Information
- **Local Web Search (SearXNG / Tavily / DuckDuckGo adapter)** + lightweight HTML-to-clean-text extractor for current weather, news, documentation lookups, or opening prices.

---

## 3. Speaker-Gated Authorization & Risk Tiers

Voice interfaces require explicit protection against background TV audio, guests, or LLM prompt injection:

| Risk Tier | Description | Minimum Identity Requirement | Confirmation Rule | Examples |
|---|---|---|---|---|
| **Tier 0 — Read Public** | Zero side effects, non-personal | Any (including `Guest`) | None | Time, weather, unit conversion, public knowledge, timers (node-local) |
| **Tier 1 — Personal Read / Low-Risk Write** | Reads personal data or reversibly updates convenience state | `Verified Speaker` (`score >= 0.55`) | None (logged to audit trail) | Personal calendar, reminders, Obsidian search, room lights, TTS settings |
| **Tier 2 — Mutating / External Side Effect** | Sends messages, mutates code/files, runs commands, accesses secrets | `Verified Speaker` (`margin >= 0.05`) | **Spoken challenge or UI button confirm** within 20s | Sending emails/Slack, running host shell scripts, deleting memory/files, unlocking doors |
| **Tier 3 — Critical / Blocked via Voice** | Irreversible destructive ops | Hardware/UI local auth only | Always blocked from voice alone | Formatting disks, credential export, wiping all speaker profiles |

### Prompt-Injection & Voice-Spoof Hardening
- **Tool Output Sandboxing**: Text returned by external websites, emails, or MCP servers is wrapped as untrusted data (`<tool_result>`), preventing web pages from hijacking the LLM into calling Tier-2 tools.
- **Confirmation Nonces**: Pending Tier-2 confirmations bind strictly to `(TurnId, ToolName, ArgumentsHash, SpeakerId)` so a different speaker cannot answer *"Yes"* to confirm another user's pending command.

---

## 4. Voice-Optimized Tool Formatting

Raw API payloads sound terrible when read by TTS. Every tool defines:
- `ExecutionSummary`: compact JSON passed back to the LLM.
- `TtsFormattingHint`: tells the LLM to convert tables, ISO timestamps, temperatures, URLs, and code hashes into natural spoken phrases matching the active language (`de`/`en`) — e.g., *"Tomorrow in Frankfurt it will be 8 degrees and cloudy"* rather than reading raw JSON keys.
- **Latency Feedback**: If a tool runs longer than `650 ms`, `Aiona.Brain` emits a subtle non-intrusive `"thinking"` chime / earcon or brief spoken acknowledgement so silence never feels like a hang.

---

## 5. Implementation Status (~65%)

| Component | Status | Notes |
|---|---|---|
| `IToolRegistry` & `AionaToolRegistry` | **Implemented (90%)** | NativeAOT-safe registration, 2-stage utterance relevance filtering, execution & audit logging |
| `SpeakerToolPolicyEvaluator` | **Implemented (90%)** | Tier 0–3 authorization checks (`Guest` restrictions + bound Tier-2 confirmation nonces) |
| Built-in Tools (`SystemDiagnosticsTool`, `ForgetRecentMemoriesTool`, `ScheduleReminderTool`) | **Implemented (100% for initial set)** | Registered in `Aiona.Host` (`/api/tools`) and verified in `Aiona.Tests` |
| `AionaBrainEngine` In-Turn Tool Loop & Spoken Tier-2 Confirmation Flow | **Planned (15%)** | Relevant tool names are passed in the prompt; parsing `ChatToolCall` responses and looping tool results back into LLM remains |
| Live MCP Client Host (`McpServerDefinition`, `McpToolMetadata`) | **Planned (10%)** | Metadata contracts defined; `stdio`/`SSE`/HTTP MCP SDK transport remaining |
