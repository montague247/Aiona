using System.Text.Json.Serialization;

namespace Aiona.Workers.Contracts;

/// <summary>Captured message entry stored inside an archived AI turn.</summary>
public sealed record AiArchiveMessageRecord(
    [property: JsonPropertyName("role")] string Role,
    [property: JsonPropertyName("content")] string Content);
