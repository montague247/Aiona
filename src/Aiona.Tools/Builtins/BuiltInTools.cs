using System.Text.Json;
using System.Text.Json.Serialization;
using Aiona.Core.Domain;
using Aiona.Core.Platform;
using Aiona.Memory.Abstractions;
using Aiona.Tools.Abstractions;

namespace Aiona.Tools.Builtins;

internal sealed record MemoryForgotSummary([property: JsonPropertyName("deleted_count")] int DeletedCount);
internal sealed record ReminderCreatedSummary([property: JsonPropertyName("intention_id")] string IntentionId, [property: JsonPropertyName("message")] string Message);

[JsonSerializable(typeof(MemoryForgotSummary))]
[JsonSerializable(typeof(ReminderCreatedSummary))]
[JsonSerializable(typeof(PlatformEnvironmentInfo))]
internal sealed partial class BuiltinToolsJsonContext : JsonSerializerContext;

public sealed class SystemDiagnosticsTool : IAionaTool
{
    public ToolDescriptor Descriptor { get; } = new(
        Name: "aiona.system.status",
        Description: "Inspect host operating system, architecture, Raspberry Pi status, and runtime IPC layout.",
        RiskTier: ToolRiskTier.Tier0ReadOnly,
        ParametersSchemaJson: """{"type":"object","properties":{}}""",
        TtsFormattingHint: "Summarize platform and architecture in one short spoken sentence.");

    public Task<ToolResult> ExecuteAsync(string argumentsJson, ToolExecutionContext context, CancellationToken cancellationToken = default)
    {
        var env = PlatformEnvironmentInfo.Detect();
        var json = JsonSerializer.Serialize(env, BuiltinToolsJsonContext.Default.PlatformEnvironmentInfo);
        var rpiNote = env.IsRaspberryPi ? $" ({env.DeviceModel ?? "Raspberry Pi"})" : string.Empty;
        return Task.FromResult(new ToolResult(
            Descriptor.Name,
            true,
            json,
            $"Running on {env.Platform}{rpiNote}, {env.Architecture} with {env.ProcessorCount} CPU cores."));
    }
}

public sealed class ForgetRecentMemoriesTool : IAionaTool
{
    private readonly IEpisodicMemoryStore _episodic;

    public ForgetRecentMemoriesTool(IEpisodicMemoryStore episodic) => _episodic = episodic;

    public ToolDescriptor Descriptor { get; } = new(
        Name: "aiona.memory.forget_recent",
        Description: "Delete verified speaker episodes recorded in the last hour.",
        RiskTier: ToolRiskTier.Tier2ConfirmRequired,
        ParametersSchemaJson: """{"type":"object","properties":{}}""",
        TtsFormattingHint: "Confirm how many recent memories were deleted.");

    public async Task<ToolResult> ExecuteAsync(string argumentsJson, ToolExecutionContext context, CancellationToken cancellationToken = default)
    {
        var deleted = await _episodic.DeleteRecentAsync(
            context.Speaker.SpeakerId,
            DateTimeOffset.UtcNow.AddHours(-1),
            cancellationToken);
        var json = JsonSerializer.Serialize(new MemoryForgotSummary(deleted), BuiltinToolsJsonContext.Default.MemoryForgotSummary);
        return new ToolResult(Descriptor.Name, true, json, $"Removed {deleted} recent episodic memory record(s).");
    }
}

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
