using System.Text.Json.Serialization;

namespace Aiona.Tools.Builtins;

internal sealed record MemoryForgotSummary([property: JsonPropertyName("deleted_count")] int DeletedCount);
