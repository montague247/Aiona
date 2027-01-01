namespace Aiona.Core.Domain;

/// <summary>Authorization risk level assigned to every executable tool.</summary>
public enum ToolRiskTier
{
    Tier0ReadOnly = 0,
    Tier1Personal = 1,
    Tier2ConfirmRequired = 2,
    Tier3Blocked = 3
}
