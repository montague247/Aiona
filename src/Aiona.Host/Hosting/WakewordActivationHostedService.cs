using Aiona.Brain.Abstractions;
using Aiona.Core.Config;
using Aiona.Workers.Contracts;
using Aiona.Workers.Runtime;
using Serilog;

namespace Aiona.Host;

/// <summary>Consumes wakeword activations from IWakewordWorker and transitions Aiona.Brain into ActiveListening.</summary>
internal sealed class WakewordActivationHostedService : BackgroundService
{
    private readonly IAionaBrain _brain;
    private readonly IWakewordWorker _wakeword;
    private readonly IWorkerSupervisor _supervisor;
    private readonly WakewordAudioArchiveStore _archiveStore;
    private readonly BrainOptions _options;
    private readonly Serilog.ILogger _log = Log.ForContext<WakewordActivationHostedService>();

    public WakewordActivationHostedService(
        IAionaBrain brain,
        IWakewordWorker wakeword,
        IWorkerSupervisor supervisor,
        WakewordAudioArchiveStore archiveStore,
        BrainOptions options)
    {
        _brain = brain;
        _wakeword = wakeword;
        _supervisor = supervisor;
        _archiveStore = archiveStore;
        _options = options;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        if (!_options.WakewordEnabled)
        {
            _supervisor.ReportStatus("wakeword", WorkerState.Stopped, "Wakeword disabled by configuration");
            _log.Information("Wakeword listener disabled by BrainOptions");
            return;
        }

        _log.Information(
            "Starting wakeword activation listener (model={Model}, threshold={Threshold:F2}, speakerId={SpeakerId}, audioArchiveActive={ArchiveActive})",
            _options.WakewordModel,
            _options.WakewordThreshold,
            _options.IdentifySpeakerOnWakeword,
            _archiveStore.IsActive);

        await foreach (var detection in _wakeword.StreamActivationsAsync(stoppingToken))
        {
            try
            {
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
                        cancellationToken: stoppingToken);
                }

                await _brain.HandleWakewordAsync(
                    detection.ModelId,
                    detection.Phrase,
                    detection.Score,
                    detection.NodeId,
                    detection.Room,
                    speaker: detection.Speaker,
                    cancellationToken: stoppingToken);
            }
            catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested)
            {
                break;
            }
            catch (Exception ex)
            {
                _log.Error(ex, "Failed to handle wakeword activation '{Phrase}'", detection.Phrase);
            }
        }
    }
}
