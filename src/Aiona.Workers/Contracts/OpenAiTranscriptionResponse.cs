using System.Text.Json.Serialization;

namespace Aiona.Workers.Contracts;

/// <summary>
/// NativeAOT response payload returned by the OpenAI Audio Transcriptions endpoint.
/// </summary>
public sealed record OpenAiTranscriptionResponse(
    [property: JsonPropertyName("text")] string? Text,
    [property: JsonPropertyName("language")] string? Language = null,
    [property: JsonPropertyName("duration")] double? Duration = null);
