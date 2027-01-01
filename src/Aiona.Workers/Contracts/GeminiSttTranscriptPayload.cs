using System.Text.Json.Serialization;

namespace Aiona.Workers.Contracts;

/// <summary>
/// Structured NativeAOT JSON payload requested from multimodal Gemini audio transcription calls.
/// </summary>
public sealed record GeminiSttTranscriptPayload(
    [property: JsonPropertyName("text")] string? Text,
    [property: JsonPropertyName("language")] string? Language = null);
