using Aiona.Tools.Abstractions;
using Serilog;

namespace Aiona.Tools.Registry;

/// <summary>NativeAOT-compatible tool registry supporting two-stage schema selection and MCP server registration.</summary>
public sealed class AionaToolRegistry : IToolRegistry
{
    private readonly IToolPolicyEvaluator _policy;
    private readonly Dictionary<string, IAionaTool> _tools = new(StringComparer.OrdinalIgnoreCase);
    private readonly ILogger _log = Log.ForContext<AionaToolRegistry>();

    public AionaToolRegistry(IToolPolicyEvaluator policy)
    {
        _policy = policy;
    }

    public void Register(IAionaTool tool)
    {
        _tools[tool.Descriptor.Name] = tool;
    }

    public IReadOnlyList<ToolDescriptor> ListAll() =>
        _tools.Values.Select(t => t.Descriptor).OrderBy(t => t.Name, StringComparer.Ordinal).ToList();

    public IReadOnlyList<ToolDescriptor> SelectRelevant(string utterance, int maxCount = 10)
    {
        var tokens = utterance.Split([' ', ',', '.', '?', '!'], StringSplitOptions.RemoveEmptyEntries);
        return _tools.Values
            .Select(t =>
            {
                var d = t.Descriptor;
                var hay = $"{d.Name} {d.Description}";
                var score = tokens.Count(tok => tok.Length >= 3 && hay.Contains(tok, StringComparison.OrdinalIgnoreCase));
                return (d, score);
            })
            .OrderByDescending(x => x.score)
            .ThenBy(x => x.d.RiskTier)
            .Take(Math.Max(1, maxCount))
            .Select(x => x.d)
            .ToList();
    }

    public async Task<ToolResult> ExecuteAsync(
        string toolName,
        string argumentsJson,
        ToolExecutionContext context,
        CancellationToken cancellationToken = default)
    {
        if (!TryResolveTool(toolName, out var tool) || tool is null)
        {
            return new ToolResult(toolName, false, """{"error":"unknown_tool"}""", $"Tool {toolName} is not registered.");
        }

        var canonicalName = tool.Descriptor.Name;
        var challenge = _policy.Evaluate(tool.Descriptor, argumentsJson, context, out var denialReason);
        if (denialReason is not null)
        {
            _log.Warning("Tool {Tool} denied for speaker {Speaker}: {Reason}", canonicalName, context.Speaker.SpeakerId, denialReason);
            return new ToolResult(canonicalName, false, """{"error":"policy_denied"}""", denialReason);
        }

        if (challenge is not null)
        {
            return new ToolResult(
                canonicalName,
                Succeeded: false,
                SummaryJson: """{"status":"confirmation_required"}""",
                SpokenHint: challenge.PromptText,
                RequiresConfirmation: true,
                ConfirmationChallenge: challenge);
        }

        _log.Information("Executing tool {Tool} for {Speaker} (turn={TurnId})", canonicalName, context.Speaker.SpeakerId, context.TurnId);
        return await tool.ExecuteAsync(argumentsJson, context, cancellationToken);
    }

    private bool TryResolveTool(string toolName, out IAionaTool? tool)
    {
        if (_tools.TryGetValue(toolName, out tool))
        {
            return true;
        }

        var dotted = toolName.Replace('_', '.');
        foreach (var pair in _tools)
        {
            if (string.Equals(pair.Key.Replace('_', '.'), dotted, StringComparison.OrdinalIgnoreCase))
            {
                tool = pair.Value;
                return true;
            }
        }

        tool = null;
        return false;
    }
}
