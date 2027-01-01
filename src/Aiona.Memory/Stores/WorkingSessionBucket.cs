using Aiona.Memory.Abstractions;

namespace Aiona.Memory.Stores;

internal sealed class WorkingSessionBucket(string sessionId)
{
    public string? ActiveSpeakerId { get; set; }
    public string LockedLanguage { get; set; } = "de";
    public string? ActiveTopic { get; set; }
    public string CompressedSummary { get; set; } = string.Empty;
    public List<WorkingTurn> Turns { get; } = [];

    public WorkingSessionState ToSnapshot() =>
        new(sessionId, ActiveSpeakerId, LockedLanguage, ActiveTopic, CompressedSummary, Turns.ToArray());
}
