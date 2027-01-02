using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using Aiona.Core.Domain;
using Aiona.Workers.Contracts;
using Aiona.Workers.Json;
using Serilog;

namespace Aiona.Workers.Runtime;

/// <summary>Supervises the Python openWakeWord + Silero VAD + Speaker ID + Whisper STT subprocess.</summary>
public sealed class PythonWakewordWorker : IWakewordWorker, IContinuousVoiceWorker, IAsyncDisposable
{
    private static readonly Encoding Utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);

    private readonly WakewordWorkerOptions _options;
    private readonly IWorkerSupervisor? _supervisor;
    private readonly ILogger _log = Log.ForContext<PythonWakewordWorker>();
    private readonly object _procGate = new();
    private readonly object _stdinGate = new();

    private string _activeModel;
    private Process? _process;
    private bool _disposed;

    public PythonWakewordWorker(WakewordWorkerOptions options, IWorkerSupervisor? supervisor = null)
    {
        _options = options;
        _supervisor = supervisor;
        _activeModel = options.ModelNameOrPath;
    }

    public async Task LoadModelAsync(string modelNameOrStem, CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(modelNameOrStem))
        {
            throw new ArgumentException("Wakeword model name cannot be empty.", nameof(modelNameOrStem));
        }

        _activeModel = modelNameOrStem.Trim();
        await SendCommandAsync(new WakewordWorkerCommand("load_model", Model: _activeModel), cancellationToken);
    }

    public Task ResetAsync(CancellationToken cancellationToken = default) =>
        SendCommandAsync(new WakewordWorkerCommand("reset"), cancellationToken);

    public Task ReloadSpeakerProfilesAsync(CancellationToken cancellationToken = default) =>
        SendCommandAsync(new WakewordWorkerCommand("reload_speakers"), cancellationToken);

    public Task SetListeningModeAsync(BrainMode mode, CancellationToken cancellationToken = default)
    {
        var wireMode = mode == BrainMode.Standby ? "standby" : "active";
        if (_options.ContinuousListeningAfterWakeword)
        {
            _supervisor?.ReportStatus(
                "stt",
                mode == BrainMode.Standby ? WorkerState.Stopped : WorkerState.Healthy,
                mode == BrainMode.Standby ? "Paused (standby)" : "Continuous STT listening");
        }

        return SendCommandAsync(new WakewordWorkerCommand("set_mode", Mode: wireMode), cancellationToken);
    }

    public Task SetTtsActiveAsync(bool active, CancellationToken cancellationToken = default) =>
        SendCommandAsync(new WakewordWorkerCommand("set_tts_active", Active: active), cancellationToken);

    public async IAsyncEnumerable<WakewordDetectionEvent> StreamActivationsAsync(
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await foreach (var voiceEvent in StreamVoiceEventsAsync(cancellationToken))
        {
            if (voiceEvent.Kind == VoiceListenerEventKind.WakewordDetected && voiceEvent.Wakeword is not null)
            {
                yield return voiceEvent.Wakeword;
            }
        }
    }

    public async IAsyncEnumerable<VoiceListenerEvent> StreamVoiceEventsAsync(
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var backoffSeconds = 1;

        while (!cancellationToken.IsCancellationRequested && !_disposed)
        {
            Process? process = null;
            Task? stderrTask = null;

            try
            {
                _supervisor?.ReportStatus("wakeword", WorkerState.Starting, $"Launching model '{_activeModel}'");
                process = StartWorkerProcess();
                lock (_procGate)
                {
                    _process = process;
                }

                stderrTask = DrainStderrAsync(process.StandardError, cancellationToken);

                while (!cancellationToken.IsCancellationRequested)
                {
                    var line = await process.StandardOutput.ReadLineAsync(cancellationToken);
                    if (line is null)
                    {
                        break;
                    }

                    var wire = WakewordWorkerProtocolParser.TryParseLine(line);
                    if (wire is null)
                    {
                        continue;
                    }

                    if (WakewordWorkerProtocolParser.TryToVoiceEvent(
                            wire,
                            _activeModel,
                            _options.NodeId,
                            _options.Room,
                            out var voiceEvent) && voiceEvent is not null)
                    {
                        backoffSeconds = 1;
                        LogVoiceEvent(voiceEvent);
                        yield return voiceEvent;
                        continue;
                    }

                    HandleLifecycleMessage(wire, ref backoffSeconds);
                }
            }
            finally
            {
                await CleanupProcessAsync(process, stderrTask);
            }

            if (cancellationToken.IsCancellationRequested || _disposed)
            {
                break;
            }

            _supervisor?.ReportStatus(
                "wakeword",
                WorkerState.Degraded,
                $"Voice worker exited; retrying in {backoffSeconds}s");
            _log.Warning("Voice worker process exited unexpectedly; restarting in {DelaySeconds}s", backoffSeconds);

            try
            {
                await Task.Delay(TimeSpan.FromSeconds(backoffSeconds), cancellationToken);
            }
            catch (OperationCanceledException)
            {
                break;
            }

            backoffSeconds = Math.Min(backoffSeconds * 2, 15);
        }

        _supervisor?.ReportStatus("wakeword", WorkerState.Stopped, "Wakeword listener stopped");
        if (_options.ContinuousListeningAfterWakeword)
        {
            _supervisor?.ReportStatus("stt", WorkerState.Stopped, "STT listener stopped");
        }
    }

    private void LogVoiceEvent(VoiceListenerEvent voiceEvent)
    {
        switch (voiceEvent.Kind)
        {
            case VoiceListenerEventKind.WakewordDetected when voiceEvent.Wakeword is { } ww:
                _log.Information(
                    "Wakeword activated: '{Phrase}' (model={Model}, score={Score:F3}, node={Node})",
                    ww.Phrase,
                    ww.ModelId,
                    ww.Score,
                    ww.NodeId);
                if (_options.ContinuousListeningAfterWakeword)
                {
                    _supervisor?.ReportStatus("stt", WorkerState.Healthy, "Continuous STT listening");
                }
                break;

            case VoiceListenerEventKind.TranscriptReceived when voiceEvent.Transcript is { } tr:
                _log.Information(
                    "STT transcript [{Lang}, {DurationMs}ms, spk={Speaker}]: {Text}",
                    tr.DetectedLanguage,
                    tr.DurationMs,
                    tr.Speaker?.DisplayName ?? "Guest",
                    tr.Text);
                break;

            case VoiceListenerEventKind.ModeChanged:
                _log.Information("Voice worker switched to {Mode} ({Reason})", voiceEvent.Mode, voiceEvent.Reason);
                if (_options.ContinuousListeningAfterWakeword)
                {
                    var isStandby = string.Equals(voiceEvent.Mode, "standby", StringComparison.OrdinalIgnoreCase);
                    _supervisor?.ReportStatus(
                        "stt",
                        isStandby ? WorkerState.Stopped : WorkerState.Healthy,
                        isStandby ? $"Standby ({voiceEvent.Reason})" : "Continuous STT listening");
                }
                break;
        }
    }

    private void HandleLifecycleMessage(WakewordWorkerWireMessage wire, ref int backoffSeconds)
    {
        if (string.Equals(wire.Type, "ready", StringComparison.OrdinalIgnoreCase))
        {
            backoffSeconds = 1;
            var phrase = string.IsNullOrWhiteSpace(wire.Phrase) ? _activeModel : wire.Phrase;
            _supervisor?.ReportStatus("wakeword", WorkerState.Healthy, $"Listening for '{phrase}'");
            if (_options.ContinuousListeningAfterWakeword)
            {
                _supervisor?.ReportStatus("stt", WorkerState.Stopped, "Standby (waiting for wake word)");
            }
            _log.Information("Voice worker ready: listening for '{Phrase}' ({Model})", phrase, wire.ModelId ?? _activeModel);
        }
        else if (string.Equals(wire.Type, "error", StringComparison.OrdinalIgnoreCase))
        {
            _supervisor?.ReportStatus("wakeword", WorkerState.Faulted, wire.Message ?? "Voice worker error");
            _log.Warning("Voice worker reported error: {Message}", wire.Message ?? "unknown error");
        }
    }

    private Process StartWorkerProcess()
    {
        var servicesDir = Path.Combine(_options.RepoRoot, "services");
        var modelsDir = ResolvePath(_options.ModelsDirectory);
        var archiveDir = ResolvePath(_options.ArchiveDirectory);
        var speakerModelsDir = ResolvePath(_options.SpeakerModelsDirectory);
        var speakerProfilesPath = ResolvePath(_options.SpeakerProfilesPath);
        var sttModelsDir = ResolvePath(_options.SttModelsDirectory);

        var startInfo = new ProcessStartInfo
        {
            FileName = _options.PythonExecutablePath,
            WorkingDirectory = _options.RepoRoot,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
            StandardInputEncoding = Utf8NoBom,
            StandardOutputEncoding = Utf8NoBom,
            StandardErrorEncoding = Utf8NoBom
        };

        startInfo.ArgumentList.Add("-m");
        startInfo.ArgumentList.Add("wakeword");
        startInfo.ArgumentList.Add("--worker");
        startInfo.ArgumentList.Add("--exit-on-stdin-eof");
        startInfo.ArgumentList.Add("--model");
        startInfo.ArgumentList.Add(_activeModel);
        startInfo.ArgumentList.Add("--models-dir");
        startInfo.ArgumentList.Add(modelsDir);
        startInfo.ArgumentList.Add("--threshold");
        startInfo.ArgumentList.Add(_options.Threshold.ToString(CultureInfo.InvariantCulture));
        startInfo.ArgumentList.Add("--debounce");
        startInfo.ArgumentList.Add(_options.DebounceSeconds.ToString(CultureInfo.InvariantCulture));
        startInfo.ArgumentList.Add("--node-id");
        startInfo.ArgumentList.Add(_options.NodeId);
        startInfo.ArgumentList.Add("--room");
        startInfo.ArgumentList.Add(_options.Room);
        startInfo.ArgumentList.Add("--audio-archive");
        startInfo.ArgumentList.Add(_options.ArchiveAudio ? "on" : "off");
        startInfo.ArgumentList.Add("--archive-dir");
        startInfo.ArgumentList.Add(archiveDir);
        startInfo.ArgumentList.Add("--archive-pre-roll");
        startInfo.ArgumentList.Add(_options.ArchivePreRollSeconds.ToString(CultureInfo.InvariantCulture));
        startInfo.ArgumentList.Add("--speaker-id");
        startInfo.ArgumentList.Add(_options.IdentifySpeakerOnWakeword ? "auto" : "off");
        startInfo.ArgumentList.Add("--speaker-model");
        startInfo.ArgumentList.Add(_options.SpeakerModel);
        startInfo.ArgumentList.Add("--speaker-models-dir");
        startInfo.ArgumentList.Add(speakerModelsDir);
        startInfo.ArgumentList.Add("--speaker-profiles");
        startInfo.ArgumentList.Add(speakerProfilesPath);
        startInfo.ArgumentList.Add("--speaker-threshold");
        startInfo.ArgumentList.Add(_options.SpeakerThreshold.ToString(CultureInfo.InvariantCulture));
        startInfo.ArgumentList.Add("--speaker-min-margin");
        startInfo.ArgumentList.Add(_options.SpeakerMinMargin.ToString(CultureInfo.InvariantCulture));

        if (_options.ContinuousListeningAfterWakeword)
        {
            startInfo.ArgumentList.Add("--continuous-stt");
            startInfo.ArgumentList.Add("--stt-model");
            startInfo.ArgumentList.Add(_options.SttModel);
            startInfo.ArgumentList.Add("--stt-models-dir");
            startInfo.ArgumentList.Add(sttModelsDir);
            startInfo.ArgumentList.Add("--stt-language-candidates");
            startInfo.ArgumentList.Add(_options.SttLanguageCandidates);
            startInfo.ArgumentList.Add("--vad-threshold");
            startInfo.ArgumentList.Add(_options.VadThreshold.ToString(CultureInfo.InvariantCulture));
            startInfo.ArgumentList.Add("--min-speech-seconds");
            startInfo.ArgumentList.Add(_options.MinSpeechSeconds.ToString(CultureInfo.InvariantCulture));
            startInfo.ArgumentList.Add("--min-silence-seconds");
            startInfo.ArgumentList.Add(_options.MinSilenceSeconds.ToString(CultureInfo.InvariantCulture));
            startInfo.ArgumentList.Add("--max-utterance-seconds");
            startInfo.ArgumentList.Add(_options.MaxUtteranceSeconds.ToString(CultureInfo.InvariantCulture));
            startInfo.ArgumentList.Add("--inactivity-timeout");
            startInfo.ArgumentList.Add(_options.InactivityTimeoutSeconds.ToString(CultureInfo.InvariantCulture));
            if (!_options.ArchiveUtterances)
            {
                startInfo.ArgumentList.Add("--no-archive-utterances");
            }
        }

        var existingPythonPath = Environment.GetEnvironmentVariable("PYTHONPATH");
        startInfo.Environment["PYTHONPATH"] = string.IsNullOrWhiteSpace(existingPythonPath)
            ? servicesDir
            : $"{servicesDir}{Path.PathSeparator}{existingPythonPath}";
        startInfo.Environment["PYTHONUNBUFFERED"] = "1";
        startInfo.Environment["AIONA_ENV"] = _options.EnvironmentName;

        var process = new Process { StartInfo = startInfo };
        if (!process.Start())
        {
            throw new InvalidOperationException($"Failed to start Python voice worker process '{_options.PythonExecutablePath}'.");
        }

        return process;
    }

    private string ResolvePath(string path) =>
        Path.IsPathRooted(path) ? path : Path.Combine(_options.RepoRoot, path);

    private async Task DrainStderrAsync(StreamReader stderr, CancellationToken cancellationToken)
    {
        try
        {
            while (!cancellationToken.IsCancellationRequested)
            {
                var line = await stderr.ReadLineAsync(cancellationToken);
                if (line is null)
                {
                    break;
                }

                if (!string.IsNullOrWhiteSpace(line))
                {
                    if (line.Contains("error", StringComparison.OrdinalIgnoreCase)
                        || line.Contains("traceback", StringComparison.OrdinalIgnoreCase)
                        || line.Contains("exception", StringComparison.OrdinalIgnoreCase)
                        || line.Contains("warning", StringComparison.OrdinalIgnoreCase))
                    {
                        _log.Warning("[voice worker stderr] {Line}", line);
                    }
                    else
                    {
                        _log.Debug("[voice worker stderr] {Line}", line);
                    }
                }
            }
        }
        catch (OperationCanceledException)
        {
        }
    }

    private Task SendCommandAsync(WakewordWorkerCommand command, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        Process? proc;
        lock (_procGate)
        {
            proc = _process;
        }

        if (proc is null || proc.HasExited)
        {
            return Task.CompletedTask;
        }

        try
        {
            var json = JsonSerializer.Serialize(command, AionaWorkersWireJsonContext.Default.WakewordWorkerCommand);
            lock (_stdinGate)
            {
                if (!proc.HasExited)
                {
                    proc.StandardInput.WriteLine(json);
                    proc.StandardInput.Flush();
                }
            }
        }
        catch (Exception ex) when (ex is IOException or InvalidOperationException or ObjectDisposedException)
        {
            _log.Debug(ex, "Skipped sending command {Command} because voice worker pipe closed", command.Command);
        }

        return Task.CompletedTask;
    }

    private async Task CleanupProcessAsync(Process? process, Task? stderrTask)
    {
        lock (_procGate)
        {
            if (ReferenceEquals(_process, process))
            {
                _process = null;
            }
        }

        if (process is not null)
        {
            try
            {
                if (!process.HasExited)
                {
                    try
                    {
                        var stopJson = JsonSerializer.Serialize(
                            new WakewordWorkerCommand("stop"),
                            AionaWorkersWireJsonContext.Default.WakewordWorkerCommand);
                        lock (_stdinGate)
                        {
                            if (!process.HasExited)
                            {
                                process.StandardInput.WriteLine(stopJson);
                                process.StandardInput.Flush();
                                process.StandardInput.Close();
                            }
                        }
                    }
                    catch
                    {
                    }

                    using var exitCts = new CancellationTokenSource(TimeSpan.FromMilliseconds(500));
                    try
                    {
                        await process.WaitForExitAsync(exitCts.Token);
                    }
                    catch (OperationCanceledException)
                    {
                        process.Kill(entireProcessTree: true);
                    }
                }
            }
            catch (Exception ex)
            {
                _log.Debug(ex, "Ignored error while stopping voice worker process");
            }
            finally
            {
                process.Dispose();
            }
        }

        if (stderrTask is not null)
        {
            try
            {
                await stderrTask;
            }
            catch
            {
            }
        }
    }

    public async ValueTask DisposeAsync()
    {
        _disposed = true;
        Process? proc;
        lock (_procGate)
        {
            proc = _process;
        }

        await CleanupProcessAsync(proc, null);
    }
}
