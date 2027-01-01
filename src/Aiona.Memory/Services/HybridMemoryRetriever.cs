using Aiona.Core.Domain;
using Aiona.Memory.Abstractions;

namespace Aiona.Memory.Services;

/// <summary>Executes parallel recall across Episodic, Semantic, Procedural, and Prospective memory tiers.</summary>
public sealed class HybridMemoryRetriever : IMemoryRetriever
{
    private readonly IEpisodicMemoryStore _episodic;
    private readonly ISemanticMemoryStore _semantic;
    private readonly IProceduralMemoryStore _procedural;
    private readonly IProspectiveMemoryStore _prospective;

    public HybridMemoryRetriever(
        IEpisodicMemoryStore episodic,
        ISemanticMemoryStore semantic,
        IProceduralMemoryStore procedural,
        IProspectiveMemoryStore prospective)
    {
        _episodic = episodic;
        _semantic = semantic;
        _procedural = procedural;
        _prospective = prospective;
    }

    public async Task<MemoryRecallResult> RecallAsync(MemoryRecallQuery query, CancellationToken cancellationToken = default)
    {
        var epTask = _episodic.SearchAsync(query.QueryText, query.Speaker, query.MaxEpisodes, query.QueryEmbedding, cancellationToken);
        var semTask = _semantic.QueryFactsAsync(query.QueryText, query.Speaker, query.MaxTriples, cancellationToken);
        var procTask = _procedural.MatchSkillsAsync(query.QueryText, query.Speaker.TrustLevel >= SpeakerTrustLevel.Verified ? query.Speaker.SpeakerId : null, query.MaxSkills, cancellationToken);
        var prospTask = _prospective.GetDueAsync(
            DateTimeOffset.UtcNow,
            activeSpeakerId: query.Speaker.TrustLevel >= SpeakerTrustLevel.Verified ? query.Speaker.SpeakerId : null,
            cancellationToken: cancellationToken);

        await Task.WhenAll(epTask, semTask, procTask, prospTask);
        return new MemoryRecallResult(epTask.Result, semTask.Result, procTask.Result, prospTask.Result);
    }
}
