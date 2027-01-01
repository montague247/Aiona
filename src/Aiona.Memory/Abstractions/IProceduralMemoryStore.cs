namespace Aiona.Memory.Abstractions;

public interface IProceduralMemoryStore
{
    Task UpsertSkillAsync(ProceduralSkill skill, CancellationToken cancellationToken = default);
    Task<IReadOnlyList<ProceduralSkill>> MatchSkillsAsync(
        string utterance,
        string? speakerId,
        int limit = 3,
        CancellationToken cancellationToken = default);
}
