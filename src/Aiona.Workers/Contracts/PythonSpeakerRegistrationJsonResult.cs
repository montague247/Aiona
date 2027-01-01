using System.Text.Json.Serialization;

namespace Aiona.Workers.Contracts;

public sealed record PythonSpeakerRegistrationJsonResult(
    [property: JsonPropertyName("status")] string? Status = null,
    [property: JsonPropertyName("speaker_id")] string? SpeakerId = null,
    [property: JsonPropertyName("name")] string? Name = null,
    [property: JsonPropertyName("language")] string? Language = null,
    [property: JsonPropertyName("samples")] int? Samples = null,
    [property: JsonPropertyName("profiles_path")] string? ProfilesPath = null);
