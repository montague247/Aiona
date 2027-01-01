using Aiona.Memory.Abstractions;

namespace Aiona.Memory.Stores;

/// <summary>Thread-safe ephemeral ring buffer for Tier 1 sensory telemetry (zero disk persistence).</summary>
public sealed class InMemorySensoryBuffer : ISensoryBuffer
{
    private readonly int _capacity;
    private readonly object _gate = new();
    private readonly LinkedList<SensoryEvent> _items = new();

    public InMemorySensoryBuffer(int capacity = 256)
    {
        _capacity = Math.Max(1, capacity);
    }

    public void Push(SensoryEvent item)
    {
        lock (_gate)
        {
            _items.AddLast(item);
            while (_items.Count > _capacity)
            {
                _items.RemoveFirst();
            }
        }
    }

    public IReadOnlyList<SensoryEvent> GetRecent(TimeSpan window)
    {
        var cutoff = DateTimeOffset.UtcNow - window;
        lock (_gate)
        {
            return _items.Where(e => e.OccurredAtUtc >= cutoff).ToList();
        }
    }

    public void Clear()
    {
        lock (_gate)
        {
            _items.Clear();
        }
    }
}

/// <summary>Thread-safe Tier 2 Working Memory tracking active sessions, turns, and language lock.</summary>
public sealed class InMemoryWorkingMemoryStore : IWorkingMemoryStore
{
    private readonly object _gate = new();
    private readonly Dictionary<string, MutableSession> _sessions = new(StringComparer.Ordinal);

    public WorkingSessionState GetOrCreateSession(string sessionId)
    {
        lock (_gate)
        {
            var s = GetOrAddLocked(sessionId);
            return s.ToSnapshot();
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

    private MutableSession GetOrAddLocked(string sessionId)
    {
        if (!_sessions.TryGetValue(sessionId, out var session))
        {
            session = new MutableSession(sessionId);
            _sessions[sessionId] = session;
        }

        return session;
    }

    private sealed class MutableSession(string sessionId)
    {
        public string? ActiveSpeakerId { get; set; }
        public string LockedLanguage { get; set; } = "de";
        public string? ActiveTopic { get; set; }
        public string CompressedSummary { get; set; } = string.Empty;
        public List<WorkingTurn> Turns { get; } = [];

        public WorkingSessionState ToSnapshot() =>
            new(sessionId, ActiveSpeakerId, LockedLanguage, ActiveTopic, CompressedSummary, Turns.ToArray());
    }
}
