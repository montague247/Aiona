using System.Text.Json.Serialization;

namespace Aiona.Core.Config;

/// <summary>Root runtime configuration for Aiona.Brain and Aiona.Host.</summary>
public sealed record BrainOptions(
    double InactivityTimeoutSeconds = 60.0,
    bool StartInStandby = true,
    string PrimaryOllamaModel = "gpt-oss:20b",
    string FastRouterModel = "qwen3:4b",
    string EmbeddingModel = "bge-m3",
    string OllamaBaseUrl = "http://127.0.0.1:11434",
    string WakewordModel = "aiona",
    string SttModel = "whisper-large-v3",
    string TtsVoice = "chatterbox-v3:de",
    string SqliteMemoryPath = "data/aiona_memory.db",
    int EpisodicRecallLimit = 6,
    int SemanticRecallLimit = 8,
    int HistoryTurns = 10,
    int MaxToolsPerTurn = 10,
    bool AllowCloudFallback = false,
    bool WakewordEnabled = true,
    double WakewordThreshold = 0.5,
    double WakewordDebounceSeconds = 2.0,
    string NodeId = "local",
    string Room = "default",
    [property: JsonPropertyName("audio_archive")] AudioArchiveOptions? AudioArchive = null,
    [property: JsonPropertyName("ai_archive")] AiArchiveOptions? AiArchive = null,
    [property: JsonPropertyName("speaker_model")] string SpeakerModel = "wespeaker-resnet34-lm",
    [property: JsonPropertyName("speaker_threshold")] double SpeakerThreshold = 0.55,
    [property: JsonPropertyName("speaker_min_margin")] double SpeakerMinMargin = 0.03,
    [property: JsonPropertyName("identify_speaker_on_wakeword")] bool IdentifySpeakerOnWakeword = true,
    [property: JsonPropertyName("continuous_listening_after_wakeword")] bool ContinuousListeningAfterWakeword = true,
    [property: JsonPropertyName("stt_min_speech_seconds")] double SttMinSpeechSeconds = 0.45,
    [property: JsonPropertyName("stt_min_silence_seconds")] double SttMinSilenceSeconds = 0.7,
    [property: JsonPropertyName("stt_max_utterance_seconds")] double SttMaxUtteranceSeconds = 20.0,
    [property: JsonPropertyName("stt_language_candidates")] string SttLanguageCandidates = "de,en",
    [property: JsonPropertyName("tts_enabled")] bool TtsEnabled = true,
    [property: JsonPropertyName("system_prompt")] string SystemPrompt = "Answer concisely in natural spoken sentences suitable for text-to-speech, matching the user's language (German or English). Avoid markdown tables or code blocks unless asked.");
