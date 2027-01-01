using Aiona.Brain.Abstractions;
using Aiona.Core.Domain;
using Aiona.Workers.Contracts;
using Serilog;

namespace Aiona.Host;

/// <summary>Logs recognized STT transcripts and speaker attribution while keeping Brain activity alive without calling an LLM.</summary>
internal class LoggingVoiceTranscriptHandler : IVoiceTranscriptHandler
{
    private readonly IAionaBrain _brain;
    private readonly Serilog.ILogger _log = Log.ForContext<LoggingVoiceTranscriptHandler>();

    public LoggingVoiceTranscriptHandler(IAionaBrain brain)
    {
        _brain = brain;
    }

    protected IAionaBrain Brain => _brain;
    protected Serilog.ILogger Logger => _log;

    public virtual Task<TurnResponse?> HandleTranscriptAsync(
        SttTranscriptEvent transcript,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _brain.TouchActivity("voice transcript");

        var speakerName = transcript.Speaker?.DisplayName ?? "Guest";
        var speakerId = transcript.Speaker?.SpeakerId ?? "guest";
        var trustLevel = transcript.Speaker?.TrustLevel ?? SpeakerTrustLevel.Guest;

        _log.Information(
            "[STT Transcript] speaker={SpeakerName} ({SpeakerId}, trust={TrustLevel}, lang={Language}, durationMs={DurationMs}, inferenceMs={InferenceMs}, archive={ArchivePath}): {Text}",
            speakerName,
            speakerId,
            trustLevel,
            transcript.DetectedLanguage,
            transcript.DurationMs,
            transcript.InferenceMs,
            transcript.AudioArchivePath ?? "none",
            transcript.Text);

        return Task.FromResult<TurnResponse?>(null);
    }
}
