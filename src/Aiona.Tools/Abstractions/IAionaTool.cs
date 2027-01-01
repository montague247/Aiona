namespace Aiona.Tools.Abstractions;

public interface IAionaTool
{
    ToolDescriptor Descriptor { get; }
    Task<ToolResult> ExecuteAsync(string argumentsJson, ToolExecutionContext context, CancellationToken cancellationToken = default);
}
