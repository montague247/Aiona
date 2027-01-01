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

/// <summary>Compresses completed Working Memory sessions into Episodic records during standby transitions.</summary>
public sealed class SessionMemoryConsolidator : IMemoryConsolidator
{
    private readonly IWorkingMemoryStore _working;
    private readonly IEpisodicMemoryStore _episodic;

    public SessionMemoryConsolidator(IWorkingMemoryStore working, IEpisodicMemoryStore episodic)
    {
        _working = working;
        _episodic = episodic;
    }

    public async Task<int> ConsolidateSessionAsync(string sessionId, SpeakerIdentity speaker, CancellationToken cancellationToken = default)
    {
        var state = _working.GetOrCreateSession(sessionId);
        if (state.RecentTurns.Count == 0)
        {
            return 0;
        }

        // Guest conversations stay ephemeral and are never archived to long-term episodic storage.
        if (speaker.TrustLevel == SpeakerTrustLevel.Guest)
        {
            _working.ClearSession(sessionId);
            return 0;
        }

        var snippet = string.Join(" | ", state.RecentTurns.TakeLast(6).Select(t => $"{t.SpeakerName}: {t.Content}"));
        var summary = string.IsNullOrWhiteSpace(state.ActiveTopic)
            ? snippet
            : $"[{state.ActiveTopic}] {snippet}";

        var record = new EpisodicRecord(
            EpisodeId: $"ep_{DateTimeOffset.UtcNow:yyyyMMdd_HHmmss}_{Guid.NewGuid().ToString("N")[..6]}",
            SpeakerId: speaker.SpeakerId,
            Visibility: MemoryVisibility.Private,
            OccurredAtUtc: DateTimeOffset.UtcNow,
            Language: state.LockedLanguage,
            Room: "default",
            Summary: summary.Length > 800 ? summary[..800] : summary,
            Entities: state.ActiveTopic is not null ? [state.ActiveTopic] : [],
            Importance: Math.Min(1.0, 0.35 + state.RecentTurns.Count * 0.08),
            RecallCount: 0,
            LastRecalledAtUtc: null);

        await _episodic.SaveAsync(record, cancellationToken);
        _working.ClearSession(sessionId);
        return 1;
    }
}
