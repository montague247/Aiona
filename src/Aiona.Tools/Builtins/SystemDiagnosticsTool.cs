using System.Text.Json;
using Aiona.Core.Domain;
using Aiona.Core.Platform;
using Aiona.Tools.Abstractions;

namespace Aiona.Tools.Builtins;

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
