using System.Threading.Channels;
using Aiona.Core.Domain;

namespace Aiona.Brain.Abstractions;

public interface IAionaBrain : IAsyncDisposable
{
    BrainStateSnapshot GetSnapshot();
    ChannelReader<BrainStateSnapshot> StateStream { get; }
    void TouchActivity(string reason = "speech");
    Task<BrainStateSnapshot> SetModeAsync(BrainMode mode, string reason = "manual", CancellationToken cancellationToken = default);
    Task<TurnResponse?> HandleWakewordAsync(string modelId, string phrase, double score, string nodeId = "local", string room = "default", string? trailingUtterance = null, SpeakerIdentity? speaker = null, CancellationToken cancellationToken = default);
    Task<TurnResponse?> SubmitVoiceTranscriptAsync(string transcript, string? detectedLanguage = null, SpeakerIdentity? speaker = null, string nodeId = "local", string room = "default", CancellationToken cancellationToken = default);
    Task<TurnResponse> HandleTurnAsync(TurnContext turn, CancellationToken cancellationToken = default);
    Task<TurnResponse> SubmitTextPromptAsync(string text, SpeakerIdentity? speaker = null, string? languageHint = null, CancellationToken cancellationToken = default);
    Task TriggerBargeInAsync(CancellationToken cancellationToken = default);
    Task<bool> CheckInactivityTimeoutAsync(DateTimeOffset nowUtc, CancellationToken cancellationToken = default);
}
