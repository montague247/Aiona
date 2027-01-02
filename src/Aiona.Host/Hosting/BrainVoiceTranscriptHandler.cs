using Aiona.Brain.Abstractions;
using Aiona.Core.Domain;
using Aiona.Workers.Contracts;
using Serilog;

namespace Aiona.Host;

/// <summary>
/// Logs recognized STT transcripts and forwards every turn to <see cref="IAionaBrain"/>
/// so the LLM decides tool invocation (speaker registration, listing, memory, reminders) and TTS output.
/// </summary>
public sealed class BrainVoiceTranscriptHandler : LoggingVoiceTranscriptHandler
{
    private readonly Serilog.ILogger _log = Log.ForContext<BrainVoiceTranscriptHandler>();

    public BrainVoiceTranscriptHandler(IAionaBrain brain)
        : base(brain)
    {
    }

    public override async Task<TurnResponse?> HandleTranscriptAsync(
        SttTranscriptEvent transcript,
        CancellationToken cancellationToken = default)
    {
        await base.HandleTranscriptAsync(transcript, cancellationToken);

        var snapshot = Brain.GetSnapshot();
        var activeSpeaker = transcript.Speaker ?? snapshot.CurrentSpeaker;
        var resolvedLang = string.IsNullOrWhiteSpace(transcript.DetectedLanguage)
            ? "en"
            : transcript.DetectedLanguage.Trim().ToLowerInvariant();

        _log.Information(
            "Dispatching STT transcript from {Speaker} ({Lang}) to AionaBrain (LLM + tools -> TTS)",
            activeSpeaker.DisplayName,
            resolvedLang);

        return await Brain.SubmitVoiceTranscriptAsync(
            transcript: transcript.Text,
            detectedLanguage: resolvedLang,
            speaker: activeSpeaker,
            nodeId: transcript.NodeId,
            room: transcript.Room,
            cancellationToken: cancellationToken);
    }
}
