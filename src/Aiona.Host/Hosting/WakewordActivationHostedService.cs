using Aiona.Brain.Abstractions;
using Aiona.Core.Config;
using Aiona.Core.Domain;
using Aiona.Workers.Contracts;
using Aiona.Workers.Runtime;
using Serilog;

namespace Aiona.Host;

/// <summary>Consumes wakeword, VAD speech-activity, and continuous STT transcript events into Aiona.Brain.</summary>
internal sealed class WakewordActivationHostedService : BackgroundService
{
    private readonly IAionaBrain _brain;
    private readonly IContinuousVoiceWorker _voiceWorker;
    private readonly IWorkerSupervisor _supervisor;
    private readonly WakewordAudioArchiveStore _archiveStore;
    private readonly BrainOptions _options;
    private readonly Serilog.ILogger _log = Log.ForContext<WakewordActivationHostedService>();

    public WakewordActivationHostedService(
        IAionaBrain brain,
        IContinuousVoiceWorker voiceWorker,
        IWorkerSupervisor supervisor,
        WakewordAudioArchiveStore archiveStore,
        BrainOptions options)
    {
        _brain = brain;
        _voiceWorker = voiceWorker;
        _supervisor = supervisor;
        _archiveStore = archiveStore;
        _options = options;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        if (!_options.WakewordEnabled)
        {
            _supervisor.ReportStatus("wakeword", WorkerState.Stopped, "Wakeword disabled by configuration");
            _supervisor.ReportStatus("stt", WorkerState.Stopped, "STT disabled with wakeword");
            _log.Information("Voice listener disabled by BrainOptions");
            return;
        }

        _log.Information(
            "Starting voice listener (wakeword={Model}, continuousStt={ContinuousStt}, speakerId={SpeakerId}, audioArchiveActive={ArchiveActive})",
            _options.WakewordModel,
            _options.ContinuousListeningAfterWakeword,
            _options.IdentifySpeakerOnWakeword,
            _archiveStore.IsActive);

        await foreach (var voiceEvent in _voiceWorker.StreamVoiceEventsAsync(stoppingToken))
        {
            try
            {
                await HandleVoiceEventAsync(voiceEvent, stoppingToken);
            }
            catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested)
            {
                break;
            }
            catch (Exception ex)
            {
                _log.Error(ex, "Failed to handle voice event {EventKind}", voiceEvent.Kind);
            }
        }
    }

    private async Task HandleVoiceEventAsync(VoiceListenerEvent voiceEvent, CancellationToken ct)
    {
        switch (voiceEvent.Kind)
        {
            case VoiceListenerEventKind.WakewordDetected when voiceEvent.Wakeword is { } detection:
                if (detection.Speaker is not null)
                {
                    _log.Information(
                        "Wakeword speaker identified: {SpeakerName} ({SpeakerId}, trust={TrustLevel}, score={Score:F3}, margin={Margin:F3})",
                        detection.Speaker.DisplayName,
                        detection.Speaker.SpeakerId,
                        detection.Speaker.TrustLevel,
                        detection.Speaker.Confidence,
                        detection.Speaker.Margin);
                }

                if (!string.IsNullOrWhiteSpace(detection.AudioArchivePath))
                {
                    _log.Information("Archived wakeword audio match: {AudioPath}", detection.AudioArchivePath);
                }
                else if (_archiveStore.IsActive)
                {
                    await _archiveStore.RecordWakewordMatchAsync(
                        detection,
                        _options,
                        source: "wakeword_worker",
                        speakerId: detection.Speaker?.SpeakerId,
                        cancellationToken: ct);
                }

                await _brain.HandleWakewordAsync(
                    detection.ModelId,
                    detection.Phrase,
                    detection.Score,
                    detection.NodeId,
                    detection.Room,
                    speaker: detection.Speaker,
                    cancellationToken: ct);
                break;

            case VoiceListenerEventKind.SpeechActivity:
                _brain.TouchActivity("voice activity");
                break;

            case VoiceListenerEventKind.TranscriptReceived when voiceEvent.Transcript is { } transcript:
                if (!string.IsNullOrWhiteSpace(transcript.AudioArchivePath))
                {
                    _log.Information("Archived STT utterance audio: {AudioPath}", transcript.AudioArchivePath);
                }
                else if (_archiveStore.IsActive)
                {
                    await _archiveStore.RecordUtteranceMatchAsync(
                        transcript,
                        _options,
                        source: "stt_worker",
                        cancellationToken: ct);
                }

                await _brain.SubmitVoiceTranscriptAsync(
                    transcript.Text,
                    transcript.DetectedLanguage,
                    transcript.Speaker,
                    transcript.NodeId,
                    transcript.Room,
                    cancellationToken: ct);
                break;

            case VoiceListenerEventKind.ModeChanged:
                if (string.Equals(voiceEvent.Mode, "standby", StringComparison.OrdinalIgnoreCase))
                {
                    await _brain.SetModeAsync(BrainMode.Standby, voiceEvent.Reason ?? "worker inactivity timeout", ct);
                }
                break;
        }
    }
}
