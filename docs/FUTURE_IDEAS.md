# Future Capabilities & Engineering Backlog

Ideas intentionally scoped beyond the core Brain + Memory + Tooling rollout, ordered by user impact and technical synergy with Aiona.

---

## 1. Acoustic UX & Real-Time Polish
- **Acoustic Echo Cancellation (AEC) + Full Voice Barge-In**: Filter TTS speaker playback from the live microphone stream (SpeexDSP / WebRTC AEC3) so users can interrupt Aiona naturally mid-sentence without having to wait or click `Stop`.
- **Sentence-Streaming LLM → TTS Pipeline**: Emit synthesized audio for sentence 1 while the LLM is still streaming sentence 2, reducing perceived reply latency by 50–70%.
- **Acoustic Earcons (Micro-Sounds)**: Subtle synthesized chimes for *Wakeword Accepted*, *Thinking/Tool Running*, *Tier-2 Confirmation Needed*, and *Entering Standby* so Aiona feels responsive even without looking at a screen.
- **Adaptive Whisper / Night Mode**: Detect ambient noise floor and time of day (plus soft spoken mic input) to automatically lower TTS volume, slow pace slightly, and prefer warmer/softer prosody.

## 2. Distributed "Omnipresent" Presence
- **Multi-Room Edge Satellites**: Lightweight audio clients (Raspberry Pi, desktop tray daemon, mobile app) streaming VAD/wakeword events with a `room` tag to the single `.NET 10` Brain, enabling room-contextual commands (*"Licht aus"* knows which room) and cross-room follow-up reminders.
- **Speaker Presence Tracking**: Short-lived decaying location map (`Dirk -> Studio @ 12:05`) for delivering **Prospective Memory** reminders to the right room and speaker.
- **Offline / Airplane Edge Profile**: Automatic switch to lightweight models (`Piper` + `3B` quantized Ollama) when running on battery or detached from home workstation.

## 3. Active Learning & Self-Improving Voice Models
- **Opt-In False-Positive & Hard-Negative Harvest**: When the user immediately says *"Nicht dich gemeint"* / dismisses a false wake, optionally save the masked 2s snippet into `models/training/hard_negatives/` and feed it directly into [train_model.py](file:///Users/vwkvvt8/Projects/Aiona/services/wakeword/train_model.py) as real in-room negative samples!
- **Auto-Refining Speaker Profiles**: High-confidence verified conversation clips (`score >= 0.78`) can gradually reinforce a speaker's embedding centroid across different mics and seasons (bounded drift check against existing speakers).

## 4. Multimodal Vision & Screen Context
- **Local Vision Tool**: Capture webcam snapshots or active window screenshots *only on explicit request* (*"Was steht auf diesem Fehlerbildschirm?"*) and route to a local multimodal model (`qwen2.5vl` / `llava`).
- **Clipboard / Active IDE Awareness (MCP)**: Query open diagnostics or clipboard context when asked coding/debugging questions.

## 5. Voice Pipeline Evaluation & Regression Suite (`Aiona.Tests` / `evals/`)
Build a repeatable golden benchmark suite before changing prompts, weights, or models:
- **Wake-Word Eval**: Recall across DE/EN speakers & Chatterbox/Piper accents vs. false positives per hour (`target_fp_per_hour`).
- **Speaker ID Eval**: Equal Error Rate (`EER`) on multi-speaker household tests.
- **Memory & RAG Eval**: Recall@K and contradiction handling on synthetic 30-day multi-speaker histories.
- **Tool Safety Eval**: Red-team suite verifying Guest voices and prompt-injected web text cannot trigger Tier-2 tools.
- **End-to-End Latency Telemetry**: Automated P50/P95 budget checks in CI/local runs.
