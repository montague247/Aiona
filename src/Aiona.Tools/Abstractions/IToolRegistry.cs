namespace Aiona.Tools.Abstractions;

public interface IToolRegistry
{
    void Register(IAionaTool tool);
    IReadOnlyList<ToolDescriptor> ListAll();
    IReadOnlyList<ToolDescriptor> SelectRelevant(string utterance, int maxCount = 10);
    Task<ToolResult> ExecuteAsync(string toolName, string argumentsJson, ToolExecutionContext context, CancellationToken cancellationToken = default);
}
