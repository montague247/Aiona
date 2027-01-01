using System.Text.Json.Serialization;

namespace Aiona.Tools.Builtins;

internal sealed record ReminderCreatedSummary(
    [property: JsonPropertyName("intention_id")] string IntentionId,
    [property: JsonPropertyName("message")] string Message);
