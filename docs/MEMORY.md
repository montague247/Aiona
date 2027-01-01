# Aiona Cognitive Memory Architecture (`Aiona.Memory`)

A voice assistant feels truly intelligent when it remembers **who** is speaking, **what** was just discussed, **relevant past experiences**, **structured facts and preferences**, **how to execute learned routines**, and **future commitments** — while strictly respecting privacy between household members and guests.

This document specifies the **6-tier memory architecture** for `Aiona.Memory` in `.NET 10`.

---

## 1. Memory Taxonomy Overview

| Tier | Memory Type | Lifespan | Scope | Primary Storage | Retrieval Strategy |
|---|---|---|---|---|---|
| **1** | **Sensory / Perceptual Buffer** | 2–30 seconds | Node / Microphone | Lock-free in-memory ring buffer | Direct tail read (zero persistence) |
| **2** | **Working Memory** | Active session (`Idle` -> purge/archive) | Session + Active Speaker | RAM (`TurnSession`) + crash snapshot | Direct inclusion in LLM context window |
| **3** | **Episodic Memory** | Days to Years | Speaker-private or Household | SQLite (`episodes` + `FTS5` + vectors) | Hybrid RRF (Vector + BM25 + Recency + Importance) |
| **4** | **Semantic Memory** | Long-lived (versioned facts) | Speaker-private / Shared / System | SQLite Knowledge Graph + Vector Index | Entity lookup + Vector + Graph 1-hop expansion |
| **5** | **Procedural Memory** | Long-lived (refined over time) | Per-speaker & System | Structured JSON/SQLite Skill Recipes | Trigger/Intent match + parameter recall |
| **6** | **Prospective Memory** | Until triggered or expired | Speaker or Room target | Persistent SQLite Scheduler Queue | Timer tick, event bus match, or speaker arrival |

---

## 2. Detailed Specification by Memory Type

### Tier 1 — Sensory / Perceptual Buffer
- **Stores**: Last ~15 seconds of VAD voice activity flags, raw wake-word trigger metadata (score, model name, audio room/node), latest `WeSpeaker` rolling scores (last `recent_window_seconds`), latest TTS output loudness & Corona bands.
- **Purpose**: Enables wake-word attribution, post-wakeword barge-in detection, acoustic ambient awareness (e.g., quiet voice at night -> whisper/softer TTS), and instant diagnostics without touching disk.
- **Privacy rule**: Ephemeral only. Never persisted to long-term storage (except opt-in local active-learning debug clips).

### Tier 2 — Working Memory
- **Stores**:
  - Rolling transcript turns for the active session (`history_turns`).
  - **Session Scratchpad**: Active topic, locked input/output language (`de` or `en`), active node (`"office"`), current verified speaker (`"Dirk"`), unresolved clarifications, and active tool call artifacts.
  - **Rolling Session Summary**: When turns exceed the fast context budget (`~8–12` turns), older turns are asynchronously compressed into a structured summary block so conversations stay coherent without bloating latency.
- **Lifecycle**: Created on wake word or UI prompt; persisted into **Episodic Memory** (for verified speakers) when returning to `Standby` after the inactivity timeout (`60s` default).

### Tier 3 — Episodic Memory ("What happened & when")
- **Stores**: Autobiographical event records summarizing interactions, decisions, emotional context, and outcomes:
  ```json
  {
    "episode_id": "ep_20261231_1150",
    "speaker_id": "dirk",
    "visibility": "private",
    "occurred_at": "2026-12-31T11:50:00+01:00",
    "language": "de",
    "room": "studio",
    "summary": "Dirk noticed German Chatterbox sounded nasal with ramona-low; switched German Chatterbox prompt preset to Amy and made per-language prosody configurable in UI.",
    "entities": ["Chatterbox", "config/ui.json", "German TTS"],
    "importance": 0.78,
    "recall_count": 3,
    "last_recalled_at": "2026-12-31T12:05:00+01:00"
  }
  ```
- **Why both Episode summaries and raw Transcripts?** Raw transcripts stay archived/compressed locally with optional TTL (`30–90 days`), while concise dense-embedded **Episode summaries** enable fast semantic search across months of history with minimal LLM prompt tokens.

### Tier 4 — Semantic Memory ("Facts, Preferences & Knowledge Graph")
- **Stores**: Timeless or temporally bounded facts, user preferences, entities, and relationships:
  - **Subject-Predicate-Object Triples** with temporal validity (`valid_from`, `valid_until`), confidence `[0.0, 1.0]`, and provenance (`source_episode_id`):
    - `(dirk, prefers_language, "de")`
    - `(dirk, prefers_reply_style, "concise_spoken")`
    - `(aiona, wakeword_phrase, "aiona")`
    - `(home_office, temperature_sensor, "sensor.office_temp")`
  - **Document / Note Chunks (Personal RAG)**: Indexed local markdown notes, project `DEV.md` files, or Obsidian vaults queried on demand via `semantic_search` / `document_rag`.
- **Conflict Resolution**: When a new fact contradicts an active fact (e.g., *"Actually, use `qwen3:14b` as my default model from now on"*), `Aiona.Memory` marks the old triple's `valid_until = now` and inserts the new triple — preserving audit history instead of silently deleting or leaving conflicting facts!

### Tier 5 — Procedural Memory ("How to do things reliably")
- **Stores**: Learned workflows, spoken macros, and tool parameter heuristics:
  - **Voice Macros / Routines**: User-defined multi-step sequences (*"Good morning"* -> weather + today's calendar + unfinished build alerts + preferred briefing tone).
  - **Tool Execution Lessons**: Remembered conventions (*"When checking project Aiona builds, run `dotnet test src/Aiona.slnx` rather than plain `pytest`"* or *"When user says 'the server light', target `light.office_rack`"*).
  - **Self-Correction Rules**: Persisted user corrections (*"Don't read URLs aloud; summarize the domain name only"*).

### Tier 6 — Prospective Memory ("Remember to do X when Y happens")
- **Stores**: Future-oriented intentions evaluated continuously by `Aiona.Brain`'s `ProactiveScheduler`:
  - **Time triggers**: Timers (*"Remind me in 15 minutes"*), recurring cron checks (*"Daily summary at 08:30"*).
  - **Speaker-presence triggers**: Triggered when `WeSpeaker` identifies a specific speaker after silence (*"Next time Dirk speaks, tell him the wakeword training job finished"*).
  - **System / Event triggers**: Triggered by background tools (`LongRunningTaskCompleted`, `OllamaPullFinished`, Home Assistant webhook).

---

## 3. Hybrid Retrieval & Scoring Pipeline

During a turn, `IMemoryRetriever.RecallAsync(TurnContext)` runs in parallel with `< 50 ms` target budget:

```mermaid
flowchart LR
    Query["User Utterance + Speaker + Room"] --> Expand["Query Rewriter & Entity Extractor"]
    Expand --> Vec["Dense Vector Search (bge-m3 / nomic-embed)"]
    Expand --> FTS["SQLite FTS5 BM25 Lexical Search"]
    Expand --> Graph["1-Hop Knowledge Graph Lookup"]
    Vec --> RRF["Reciprocal Rank Fusion + Privacy Filter"]
    FTS --> RRF
    Graph --> RRF
    RRF --> Rerank["Composite Score: Relevance x RecencyDecay x Importance"]
    Rerank --> Budget["Token-Budgeted Context Pack (max ~800 tokens)"]
```

- **Privacy Filter First**: SQL `WHERE` clause restricts every query to `visibility = 'household' OR (visibility = 'private' AND owner_speaker_id = @speakerId AND @speakerConfidence >= @minThreshold)`. Unrecognized (`Guest`) voices **never** see private memories.
- **Composite Ranking Formula**:
  $$\text{Score} = w_{\text{rrf}} \cdot \text{RRF}(d) + w_{\text{rec}} \cdot \exp\left(-\lambda \cdot \Delta t_{\text{days}}\right) + w_{\text{imp}} \cdot \text{Importance}(d)$$
  Recalled memories reinforce slightly (`recall_count++`), mimicking biological spacing effects while letting stale trivia fade.

---

## 4. Memory Consolidation ("Sleep Cycle") & Forgetting

A background `.NET` `BackgroundService` runs during extended `Standby` idle windows (e.g., idle > 30 minutes or scheduled night maintenance):

1. **Episode Compression**: Turns completed sessions from Working Memory into clean `Episode` summaries with extracted entities and importance scores.
2. **Semantic Extraction**: Extracts durable preferences/facts into Versioned Semantic Triples, superseding contradicted older facts.
3. **Deduplication & Decay**: Merges near-duplicate episodes/facts (cosine > `0.92`) and prunes ephemeral low-importance chatter past retention thresholds.
4. **User Sovereignty ("Right to Forget")**: Voice commands and UI inspector allow instant deletion:
   - `"Forget what we just talked about"` -> purges current session + latest episode.
   - `"What do you remember about X?"` -> transparent recall & attribution.
   - `"Delete all my memories from today"` -> scoped transactional wipe.

---

## 5. Storage Architecture & `.NET 10` Abstractions

Core interfaces in `Aiona.Memory`:

- `IWorkingMemoryStore` — Active session window & scratchpad checkpoints.
- `IEpisodicMemoryStore` — Hybrid vector + FTS5 episode log.
- `ISemanticMemoryStore` — Versioned facts/triples + document RAG chunks.
- `IProceduralMemoryStore` — Learned macros, tool recipes, & user constraints.
- `IProspectiveMemoryStore` — Reminders, event triggers, and presence intentions.
- `IMemoryConsolidator` — Background extraction, deduplication, and decay engine.

**Default Storage Engine**: Local **SQLite** (WAL mode) + `FTS5` + `sqlite-vec` (or in-memory SIMD `TensorPrimitives.CosineSimilarity` over encrypted BLOB vectors in `.NET 10` — extremely fast up to ~250k records with zero external containers!).
**Optional Scale-Out Adapter**: Clean provider swap to **Qdrant / PostgreSQL (`pgvector`) / Elasticsearch** (mirroring `Charon.Elastic`) and envelope encryption via `Charon.Core` cryptographic helpers.

---

## 6. Implementation Status (~80%)

| Component | Status | Notes |
|---|---|---|
| `SensoryBuffer` (`InMemorySensoryBuffer`) & `WorkingMemoryStore` (`InMemoryWorkingMemoryStore`) | **Implemented (100%)** | Bounded sensory ring buffer & session turn/scratchpad store |
| `SqliteEpisodicMemoryStore`, `SqliteSemanticMemoryStore`, `SqliteProceduralMemoryStore`, `SqliteProspectiveMemoryStore` | **Implemented (90%)** | SQLite schema, `FTS5` search, vector cosine scoring, speaker visibility filters, temporal contradiction superseding, tested in `Aiona.Tests` |
| `HybridMemoryRetriever` & `SessionMemoryConsolidator` | **Implemented (85%)** | Parallel 4-store recall & standby session archiving (skips `Guest`); manual vector generation / `bge-m3` auto-embedding call from Brain remaining |
| Background Sleep-Cycle Compaction, LLM Triple Extraction, Local RAG (`DocumentChunk`), & DB Encryption | **Planned (10%)** | Interfaces/types prepared; background `IHostedService` compaction and `Charon.Core` encryption remaining |
