namespace Aiona.Memory.Abstractions;

public sealed record MemoryRecallResult(
    IReadOnlyList<EpisodicRecord> Episodes,
    IReadOnlyList<SemanticTriple> Facts,
    IReadOnlyList<ProceduralSkill> Skills,
    IReadOnlyList<ProspectiveIntention> DueIntentions);
