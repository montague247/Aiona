using System.Text.Json.Serialization;

namespace Aiona.Host;

public sealed record ModeRequest([property: JsonPropertyName("mode")] string Mode);
