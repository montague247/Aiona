using Aiona.Core.Domain;

namespace Aiona.Tools.Abstractions;

public sealed record ToolDescriptor(
    string Name,
    string Description,
    ToolRiskTier RiskTier,
    string ParametersSchemaJson,
    string TtsFormattingHint,
    string Source = "builtin");
