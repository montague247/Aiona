namespace Aiona.Memory.Abstractions;

public interface IWorkingMemoryStore
{
    WorkingSessionState GetOrCreateSession(string sessionId);
    void AppendTurn(string sessionId, WorkingTurn turn);
    void UpdateScratchpad(string sessionId, string? activeSpeakerId, string? lockedLanguage, string? topic);
    void CompressOldTurns(string sessionId, int keepRecentTurns, string summary);
    void ClearSession(string sessionId);
}
