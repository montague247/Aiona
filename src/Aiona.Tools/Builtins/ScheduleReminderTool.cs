using System.Text.Json;
using Aiona.Core.Domain;
using Aiona.Memory.Abstractions;
using Aiona.Tools.Abstractions;

namespace Aiona.Tools.Builtins;

public sealed class ScheduleReminderTool : IAionaTool
{
    private readonly IProspectiveMemoryStore _prospective;

    public ScheduleReminderTool(IProspectiveMemoryStore prospective) => _prospective = prospective;

    public ToolDescriptor Descriptor { get; } = new(
        Name: "aiona.memory.remind",
        Description: "Schedule a prospective reminder for a speaker or room.",
        RiskTier: ToolRiskTier.Tier1Personal,
        ParametersSchemaJson: """{"type":"object","properties":{"message":{"type":"string"},"minutes":{"type":"number"}},"required":["message"]}""",
        TtsFormattingHint: "Confirm the reminder message and delay naturally.");

    public async Task<ToolResult> ExecuteAsync(string argumentsJson, ToolExecutionContext context, CancellationToken cancellationToken = default)
    {
        string message = "Reminder";
        double minutes = 10.0;
        using (var doc = JsonDocument.Parse(string.IsNullOrWhiteSpace(argumentsJson) ? "{}" : argumentsJson))
        {
            if (doc.RootElement.TryGetProperty("message", out var msgEl) && msgEl.ValueKind == JsonValueKind.String)
            {
                message = msgEl.GetString() ?? message;
            }
            if (doc.RootElement.TryGetProperty("minutes", out var minEl) && minEl.ValueKind == JsonValueKind.Number)
            {
                minutes = Math.Max(0.1, minEl.GetDouble());
            }
        }

        var intention = new ProspectiveIntention(
            IntentionId: $"rem_{Guid.NewGuid().ToString("N")[..8]}",
            TargetSpeakerId: context.Speaker.SpeakerId,
            TargetRoom: context.Room,
            TriggerKind: ProspectiveTriggerKind.Time,
            TriggerAtUtc: DateTimeOffset.UtcNow.AddMinutes(minutes),
            EventKey: null,
            Message: message,
            Completed: false,
            CreatedAtUtc: DateTimeOffset.UtcNow);

        await _prospective.ScheduleAsync(intention, cancellationToken);
        var json = JsonSerializer.Serialize(new ReminderCreatedSummary(intention.IntentionId, message), BuiltinToolsJsonContext.Default.ReminderCreatedSummary);
        return new ToolResult(Descriptor.Name, true, json, $"Reminder scheduled in {minutes:0.#} minute(s): {message}");
    }
}
