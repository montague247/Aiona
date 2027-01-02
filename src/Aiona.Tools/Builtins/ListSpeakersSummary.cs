using System.Text.Json.Serialization;

namespace Aiona.Tools.Builtins;

/// <summary>Structured summary returned by <see cref="ListSpeakersTool"/>.</summary>
public sealed record ListSpeakersSummary(
    [property: JsonPropertyName("count")] int Count,
    [property: JsonPropertyName("language")] string Language,
    [property: JsonPropertyName("profiles_path")] string ProfilesPath,
    [property: JsonPropertyName("prompt_text")] string PromptText,
    [property: JsonPropertyName("speakers")] IReadOnlyList<RegisteredSpeakerProfileInfo> Speakers);
