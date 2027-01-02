using System.Text.Json.Serialization;

namespace Aiona.Workers.Contracts;

/// <summary>JSON-Lines command sent to <c>python -m tts --worker</c> over stdin.</summary>
public sealed record TtsWorkerCommand(
    [property: JsonPropertyName("cmd")] string Cmd,
    [property: JsonPropertyName("turn_id")] string? TurnId = null,
    [property: JsonPropertyName("text")] string? Text = null,
    [property: JsonPropertyName("voice")] string? Voice = null,
    [property: JsonPropertyName("language")] string? Language = null);
