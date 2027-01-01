using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text.Json;
using Aiona.Workers.Contracts;
using Aiona.Workers.Json;
using Serilog;

namespace Aiona.Workers.Runtime;

/// <summary>Supervises the Python openWakeWord subprocess and streams wakeword activation events.</summary>
public sealed class PythonWakewordWorker : IWakewordWorker, IAsyncDisposable
{
    private readonly WakewordWorkerOptions _options;
    private readonly IWorkerSupervisor? _supervisor;
    private readonly ILogger _log = Log.ForContext<PythonWakewordWorker>();
    private readonly object _procGate = new();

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
        await SendCommandAsync(new WakewordWorkerCommand("load_model", _activeModel), cancellationToken);
    }

    public Task ResetAsync(CancellationToken cancellationToken = default) =>
        SendCommandAsync(new WakewordWorkerCommand("reset"), cancellationToken);

    public Task ReloadSpeakerProfilesAsync(CancellationToken cancellationToken = default) =>
        SendCommandAsync(new WakewordWorkerCommand("reload_speakers"), cancellationToken);

    public async IAsyncEnumerable<WakewordDetectionEvent> StreamActivationsAsync(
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

                    if (WakewordWorkerProtocolParser.TryToDetectionEvent(
                            wire,
                            _activeModel,
                            _options.NodeId,
                            _options.Room,
                            out var detection) && detection is not null)
                    {
                        backoffSeconds = 1;
                        _log.Information(
                            "Wakeword activated: '{Phrase}' (model={Model}, score={Score:F3}, node={Node})",
                            detection.Phrase,
                            detection.ModelId,
                            detection.Score,
                            detection.NodeId);
                        yield return detection;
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
                $"Wakeword worker exited; retrying in {backoffSeconds}s");
            _log.Warning("Wakeword worker process exited unexpectedly; restarting in {DelaySeconds}s", backoffSeconds);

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
    }

    private void HandleLifecycleMessage(WakewordWorkerWireMessage wire, ref int backoffSeconds)
    {
        if (string.Equals(wire.Type, "ready", StringComparison.OrdinalIgnoreCase))
        {
            backoffSeconds = 1;
            var phrase = string.IsNullOrWhiteSpace(wire.Phrase) ? _activeModel : wire.Phrase;
            _supervisor?.ReportStatus("wakeword", WorkerState.Healthy, $"Listening for '{phrase}'");
            _log.Information("Wakeword worker ready: listening for '{Phrase}' ({Model})", phrase, wire.ModelId ?? _activeModel);
        }
        else if (string.Equals(wire.Type, "error", StringComparison.OrdinalIgnoreCase))
        {
            _supervisor?.ReportStatus("wakeword", WorkerState.Faulted, wire.Message ?? "Wakeword worker error");
            _log.Warning("Wakeword worker reported error: {Message}", wire.Message ?? "unknown error");
        }
    }

    private Process StartWorkerProcess()
    {
        var servicesDir = Path.Combine(_options.RepoRoot, "services");
        var modelsDir = Path.IsPathRooted(_options.ModelsDirectory)
            ? _options.ModelsDirectory
            : Path.Combine(_options.RepoRoot, _options.ModelsDirectory);
        var archiveDir = Path.IsPathRooted(_options.ArchiveDirectory)
            ? _options.ArchiveDirectory
            : Path.Combine(_options.RepoRoot, _options.ArchiveDirectory);
        var speakerModelsDir = Path.IsPathRooted(_options.SpeakerModelsDirectory)
            ? _options.SpeakerModelsDirectory
            : Path.Combine(_options.RepoRoot, _options.SpeakerModelsDirectory);
        var speakerProfilesPath = Path.IsPathRooted(_options.SpeakerProfilesPath)
            ? _options.SpeakerProfilesPath
            : Path.Combine(_options.RepoRoot, _options.SpeakerProfilesPath);

        var startInfo = new ProcessStartInfo
        {
            FileName = _options.PythonExecutablePath,
            WorkingDirectory = _options.RepoRoot,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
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

        var existingPythonPath = Environment.GetEnvironmentVariable("PYTHONPATH");
        startInfo.Environment["PYTHONPATH"] = string.IsNullOrWhiteSpace(existingPythonPath)
            ? servicesDir
            : $"{servicesDir}{Path.PathSeparator}{existingPythonPath}";
        startInfo.Environment["PYTHONUNBUFFERED"] = "1";
        startInfo.Environment["AIONA_ENV"] = _options.EnvironmentName;

        var process = new Process { StartInfo = startInfo };
        if (!process.Start())
        {
            throw new InvalidOperationException($"Failed to start Python wakeword process '{_options.PythonExecutablePath}'.");
        }

        return process;
    }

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
                    _log.Debug("[wakeword stderr] {Line}", line);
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
            var json = JsonSerializer.Serialize(command, AionaWorkersJsonContext.Default.WakewordWorkerCommand);
            proc.StandardInput.WriteLine(json);
            proc.StandardInput.Flush();
        }
        catch (Exception ex) when (ex is IOException or InvalidOperationException or ObjectDisposedException)
        {
            _log.Debug(ex, "Skipped sending command {Command} because wakeword worker pipe closed", command.Command);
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
                            AionaWorkersJsonContext.Default.WakewordWorkerCommand);
                        await process.StandardInput.WriteLineAsync(stopJson);
                        await process.StandardInput.FlushAsync();
                        process.StandardInput.Close();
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
                _log.Debug(ex, "Ignored error while stopping wakeword worker process");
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
