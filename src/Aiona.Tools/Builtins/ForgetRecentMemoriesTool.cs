using System.Text.Json;
using Aiona.Core.Domain;
using Aiona.Memory.Abstractions;
using Aiona.Tools.Abstractions;

namespace Aiona.Tools.Builtins;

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
