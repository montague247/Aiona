using Aiona.Core.Domain;
using Aiona.Tools.Abstractions;

namespace Aiona.Tests;

internal sealed class RecordingToolRegistry : IToolRegistry
{
    private readonly IToolRegistry _inner;

    public RecordingToolRegistry(IToolRegistry inner)
    {
        _inner = inner;
    }

    public List<(string ToolName, string ArgsJson, ToolResult Result)> Invocations { get; } = [];

    public void Register(IAionaTool tool) => _inner.Register(tool);

    public IReadOnlyList<ToolDescriptor> ListAll() => _inner.ListAll();

    public IReadOnlyList<ToolDescriptor> SelectRelevant(string utterance, int maxCount = 10) =>
        _inner.SelectRelevant(utterance, maxCount);

    public async Task<ToolResult> ExecuteAsync(
        string toolName,
        string argumentsJson,
        ToolExecutionContext context,
        CancellationToken cancellationToken = default)
    {
        var result = await _inner.ExecuteAsync(toolName, argumentsJson, context, cancellationToken);
        Invocations.Add((toolName, argumentsJson, result));
        return result;
    }
}
