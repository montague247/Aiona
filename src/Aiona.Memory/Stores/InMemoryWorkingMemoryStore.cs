using Aiona.Memory.Abstractions;

namespace Aiona.Memory.Stores;

/// <summary>Thread-safe Tier 2 Working Memory tracking active sessions, turns, and language lock.</summary>
public sealed class InMemoryWorkingMemoryStore : IWorkingMemoryStore
{
    private readonly object _gate = new();
    private readonly Dictionary<string, WorkingSessionBucket> _sessions = new(StringComparer.Ordinal);

    public WorkingSessionState GetOrCreateSession(string sessionId)
    {
        lock (_gate)
        {
            return GetOrAddLocked(sessionId).ToSnapshot();
        }
    }

    public void AppendTurn(string sessionId, WorkingTurn turn)
    {
        lock (_gate)
        {
            var s = GetOrAddLocked(sessionId);
            s.Turns.Add(turn);
            if (!string.IsNullOrWhiteSpace(turn.Language))
            {
                s.LockedLanguage = turn.Language;
            }
        }
    }

    public void UpdateScratchpad(string sessionId, string? activeSpeakerId, string? lockedLanguage, string? topic)
    {
        lock (_gate)
        {
            var s = GetOrAddLocked(sessionId);
            if (activeSpeakerId is not null) s.ActiveSpeakerId = activeSpeakerId;
            if (!string.IsNullOrWhiteSpace(lockedLanguage)) s.LockedLanguage = lockedLanguage;
            if (topic is not null) s.ActiveTopic = topic;
        }
    }

    public void CompressOldTurns(string sessionId, int keepRecentTurns, string summary)
    {
        lock (_gate)
        {
            var s = GetOrAddLocked(sessionId);
            if (s.Turns.Count > keepRecentTurns && keepRecentTurns >= 0)
            {
                var removeCount = s.Turns.Count - keepRecentTurns;
                s.Turns.RemoveRange(0, removeCount);
            }

            if (!string.IsNullOrWhiteSpace(summary))
            {
                s.CompressedSummary = string.IsNullOrWhiteSpace(s.CompressedSummary)
                    ? summary
                    : $"{s.CompressedSummary}\n{summary}";
            }
        }
    }

    public void ClearSession(string sessionId)
    {
        lock (_gate)
        {
            _sessions.Remove(sessionId);
        }
    }

    private WorkingSessionBucket GetOrAddLocked(string sessionId)
    {
        if (!_sessions.TryGetValue(sessionId, out var session))
        {
            session = new WorkingSessionBucket(sessionId);
            _sessions[sessionId] = session;
        }

        return session;
    }
}
