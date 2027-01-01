using System.Text.Json.Serialization;

namespace Aiona.Workers.Contracts;

public sealed record WakewordWorkerCommand(
    [property: JsonPropertyName("command")] string Command,
    [property: JsonPropertyName("model")] string? Model = null,
    [property: JsonPropertyName("mode")] string? Mode = null,
    [property: JsonPropertyName("active")] bool? Active = null);
