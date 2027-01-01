using Aiona.Core.Domain;

namespace Aiona.Memory.Abstractions;

public interface ISensoryBuffer
{
    void Push(SensoryEvent item);
    IReadOnlyList<SensoryEvent> GetRecent(TimeSpan window);
    void Clear();
}

public interface IWorkingMemoryStore
{
    WorkingSessionState GetOrCreateSession(string sessionId);
    void AppendTurn(string sessionId, WorkingTurn turn);
    void UpdateScratchpad(string sessionId, string? activeSpeakerId, string? lockedLanguage, string? topic);
    void CompressOldTurns(string sessionId, int keepRecentTurns, string summary);
    void ClearSession(string sessionId);
}

public interface IEpisodicMemoryStore
{
    Task SaveAsync(EpisodicRecord record, CancellationToken cancellationToken = default);
    Task<IReadOnlyList<EpisodicRecord>> SearchAsync(
        string queryText,
        SpeakerIdentity speaker,
        int limit = 6,
        float[]? queryEmbedding = null,
        CancellationToken cancellationToken = default);
    Task<int> DeleteRecentAsync(string? speakerId, DateTimeOffset sinceUtc, CancellationToken cancellationToken = default);
}

public interface ISemanticMemoryStore
{
    /// <summary>Asserts a triple; supersedes any conflicting active triple with same (Subject, Predicate, Owner, Visibility).</summary>
    Task AssertFactAsync(SemanticTriple triple, CancellationToken cancellationToken = default);
    Task<IReadOnlyList<SemanticTriple>> QueryFactsAsync(
        string queryText,
        SpeakerIdentity speaker,
        int limit = 8,
        CancellationToken cancellationToken = default);
}

public interface IProceduralMemoryStore
{
    Task UpsertSkillAsync(ProceduralSkill skill, CancellationToken cancellationToken = default);
    Task<IReadOnlyList<ProceduralSkill>> MatchSkillsAsync(
        string utterance,
        string? speakerId,
        int limit = 3,
        CancellationToken cancellationToken = default);
}

public interface IProspectiveMemoryStore
{
    Task ScheduleAsync(ProspectiveIntention intention, CancellationToken cancellationToken = default);
    Task<IReadOnlyList<ProspectiveIntention>> GetDueAsync(
        DateTimeOffset nowUtc,
        string? activeSpeakerId = null,
        string? activeRoom = null,
        string? eventKey = null,
        CancellationToken cancellationToken = default);
    Task MarkCompletedAsync(string intentionId, CancellationToken cancellationToken = default);
}

public interface IMemoryRetriever
{
    Task<MemoryRecallResult> RecallAsync(MemoryRecallQuery query, CancellationToken cancellationToken = default);
}

public interface IMemoryConsolidator
{
    Task<int> ConsolidateSessionAsync(string sessionId, SpeakerIdentity speaker, CancellationToken cancellationToken = default);
}
