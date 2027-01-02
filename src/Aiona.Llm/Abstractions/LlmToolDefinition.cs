namespace Aiona.Llm.Abstractions;

/// <summary>Tool schema metadata supplied to an LLM chat provider for native function calling.</summary>
public sealed record LlmToolDefinition(
    string Name,
    string Description,
    string ParametersSchemaJson,
    string? TtsFormattingHint = null);
