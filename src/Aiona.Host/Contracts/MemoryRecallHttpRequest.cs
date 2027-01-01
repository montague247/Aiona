using System.Text.Json.Serialization;

namespace Aiona.Host;

public sealed record MemoryRecallHttpRequest([property: JsonPropertyName("query")] string Query);
