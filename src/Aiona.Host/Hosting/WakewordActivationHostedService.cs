using System.Threading.Channels;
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
    private readonly IVoiceTranscriptHandler _transcriptHandler;
    private readonly BrainOptions _options;
    private readonly Serilog.ILogger _log = Log.ForContext<WakewordActivationHostedService>();

    public WakewordActivationHostedService(
        IAionaBrain brain,
        IContinuousVoiceWorker voiceWorker,
        IWorkerSupervisor supervisor,
        WakewordAudioArchiveStore archiveStore,
        IVoiceTranscriptHandler transcriptHandler,
        BrainOptions options)
    {
        _brain = brain;
        _voiceWorker = voiceWorker;
        _supervisor = supervisor;
        _archiveStore = archiveStore;
        _transcriptHandler = transcriptHandler;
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

        var transcriptChannel = Channel.CreateBounded<SttTranscriptEvent>(
            new BoundedChannelOptions(16)
            {
                SingleReader = true,
                FullMode = BoundedChannelFullMode.DropOldest,
            });

        var transcriptWorker = ProcessTranscriptsAsync(transcriptChannel.Reader, stoppingToken);
        var stateSyncWorker = SyncTtsStateAsync(stoppingToken);

        try
        {
            await foreach (var voiceEvent in _voiceWorker.StreamVoiceEventsAsync(stoppingToken))
            {
                try
                {
                    await HandleVoiceEventAsync(voiceEvent, transcriptChannel.Writer, stoppingToken);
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
        finally
        {
            transcriptChannel.Writer.TryComplete();
            await Task.WhenAll(transcriptWorker, stateSyncWorker);
        }
    }

    private async Task HandleVoiceEventAsync(
        VoiceListenerEvent voiceEvent,
        ChannelWriter<SttTranscriptEvent> transcriptWriter,
        CancellationToken ct)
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

                var currentMode = _brain.GetSnapshot().Mode;
                if (currentMode is BrainMode.Thinking or BrainMode.Speaking)
                {
                    await _brain.TriggerBargeInAsync(ct);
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

                await transcriptWriter.WriteAsync(transcript, ct);
                break;

            case VoiceListenerEventKind.ModeChanged:
                if (string.Equals(voiceEvent.Mode, "standby", StringComparison.OrdinalIgnoreCase))
                {
                    await _brain.SetModeAsync(BrainMode.Standby, voiceEvent.Reason ?? "worker inactivity timeout", ct);
                }
                break;
        }
    }

    private async Task ProcessTranscriptsAsync(ChannelReader<SttTranscriptEvent> reader, CancellationToken ct)
    {
        try
        {
            await foreach (var transcript in reader.ReadAllAsync(ct))
            {
                try
                {
                    await _transcriptHandler.HandleTranscriptAsync(transcript, ct);
                }
                catch (OperationCanceledException) when (ct.IsCancellationRequested)
                {
                    break;
                }
                catch (Exception ex)
                {
                    _log.Error(ex, "Failed to process queued STT transcript");
                }
            }
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
        }
    }

    private async Task SyncTtsStateAsync(CancellationToken ct)
    {
        var lastTtsActive = false;
        try
        {
            await foreach (var snapshot in _brain.StateStream.ReadAllAsync(ct))
            {
                var isSpeaking = snapshot.Mode == BrainMode.Speaking;
                if (isSpeaking == lastTtsActive)
                {
                    continue;
                }

                lastTtsActive = isSpeaking;
                try
                {
                    await _voiceWorker.SetTtsActiveAsync(isSpeaking, ct);
                }
                catch (OperationCanceledException) when (ct.IsCancellationRequested)
                {
                    break;
                }
                catch (Exception ex)
                {
                    _log.Debug(ex, "Failed to synchronize TTS active state ({IsSpeaking}) to voice worker", isSpeaking);
                }
            }
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
        }
        finally
        {
            if (lastTtsActive)
            {
                try
                {
                    await _voiceWorker.SetTtsActiveAsync(false, CancellationToken.None);
                }
                catch
                {
                }
            }
        }
    }
}
