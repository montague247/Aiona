namespace Aiona.Memory.Abstractions;

/// <summary>Tier 5: Learned routine, spoken macro, or tool recipe.</summary>
public sealed record ProceduralSkill(
    string SkillId,
    string TriggerPhrase,
    string? OwnerSpeakerId,
    MemoryVisibility Visibility,
    string Description,
    IReadOnlyList<string> Steps,
    int SuccessCount,
    DateTimeOffset UpdatedAtUtc);
