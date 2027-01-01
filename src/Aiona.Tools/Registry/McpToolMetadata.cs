using Aiona.Core.Domain;

namespace Aiona.Tools.Registry;

public sealed record McpToolMetadata(
    string ServerId,
    string Name,
    string Description,
    string InputSchemaJson,
    ToolRiskTier RiskTier = ToolRiskTier.Tier1Personal);
