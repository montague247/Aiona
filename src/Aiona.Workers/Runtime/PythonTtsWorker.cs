using System.Diagnostics;
using System.Text;
using System.Text.Json;
using Aiona.Core.Domain;
using Aiona.Workers.Contracts;
using Aiona.Workers.Json;
using Serilog;

namespace Aiona.Workers.Runtime;

/// <summary>
/// Persistent NativeAOT-compatible TTS worker supervising <c>python -m tts --worker</c>
/// (Piper and Chatterbox Multilingual V3) with streaming Corona FFT telemetry and barge-in stop support.
/// </summary>
public sealed class PythonTtsWorker : ITtsWorker, IAsyncDisposable
{
    public const string WorkerIdName = "tts";

    private readonly TtsWorkerOptions _options;
    private readonly IWorkerSupervisor? _supervisor;
    private readonly ILogger _log = Log.ForContext<PythonTtsWorker>();

    private readonly SemaphoreSlim _speakLock = new(1, 1);
    private readonly SemaphoreSlim _lifecycleLock = new(1, 1);
    private readonly object _pendingGate = new();

    private Process? _process;
    private Task? _stdoutLoop;
    private Task? _stderrLoop;
    private CancellationTokenSource? _processCts;
    private TaskCompletionSource<bool>? _readyTcs;
    private TaskCompletionSource<bool>? _activeSpeakTcs;
    private Action<CoronaTelemetry>? _activeTelemetryCallback;

    public PythonTtsWorker(TtsWorkerOptions options, IWorkerSupervisor? supervisor = null)
    {
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _supervisor = supervisor;
    }

    public async Task SpeakAsync(
        TtsSpeakRequest request,
        Action<CoronaTelemetry>? onTelemetry = null,
        CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(request.Text))
        {
            return;
        }

        await _speakLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await EnsureStartedAsync(cancellationToken).ConfigureAwait(false);

            var doneTcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            lock (_pendingGate)
            {
                _activeSpeakTcs = doneTcs;
                _activeTelemetryCallback = onTelemetry;
            }

            await using var reg = cancellationToken.Register(() => _ = StopAsync(CancellationToken.None));

            var voiceSpec = string.IsNullOrWhiteSpace(request.VoiceSpec)
                ? _options.DefaultVoice
                : request.VoiceSpec.Trim();
            var cmd = new TtsWorkerCommand(
                Cmd: "speak",
                TurnId: request.TurnId,
                Text: request.Text,
                Voice: voiceSpec,
                Language: request.Language);
            await SendCommandAsync(cmd, cancellationToken).ConfigureAwait(false);

            await doneTcs.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            lock (_pendingGate)
            {
                _activeSpeakTcs = null;
                _activeTelemetryCallback = null;
            }

            _speakLock.Release();
        }
    }

    public async Task StopAsync(CancellationToken cancellationToken = default)
    {
        try
        {
            await SendCommandAsync(new TtsWorkerCommand("stop"), cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _log.Debug(ex, "Unable to send stop command to Python TTS worker");
        }
    }

    private async Task EnsureStartedAsync(CancellationToken cancellationToken)
    {
        await _lifecycleLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (_process is { HasExited: false })
            {
                return;
            }

            CleanupProcessLocked();

            _processCts = new CancellationTokenSource();
            _readyTcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

            var servicesDir = Path.Combine(_options.RepoRoot, "services");
            var startInfo = new ProcessStartInfo
            {
                FileName = _options.PythonExecutablePath,
                WorkingDirectory = _options.RepoRoot,
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
                StandardInputEncoding = Encoding.UTF8,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8,
            };

            startInfo.ArgumentList.Add("-u");
            startInfo.ArgumentList.Add("-m");
            startInfo.ArgumentList.Add("tts");
            startInfo.ArgumentList.Add("--worker");
            startInfo.ArgumentList.Add("--default-voice");
            startInfo.ArgumentList.Add(_options.DefaultVoice);

            var existingPyPath = Environment.GetEnvironmentVariable("PYTHONPATH");
            startInfo.Environment["PYTHONPATH"] = string.IsNullOrWhiteSpace(existingPyPath)
                ? servicesDir
                : $"{servicesDir}{Path.PathSeparator}{existingPyPath}";

            var proc = new Process { StartInfo = startInfo };
            if (!proc.Start())
            {
                throw new InvalidOperationException("Failed to start Python TTS worker process.");
            }

            _process = proc;
            _supervisor?.ReportStatus(WorkerIdName, WorkerState.Starting, "Starting Python TTS worker");
            _log.Information("Started Python TTS worker PID={Pid} (voice={Voice})", proc.Id, _options.DefaultVoice);

            var loopCt = _processCts.Token;
            _stdoutLoop = Task.Run(() => ReadStdoutLoopAsync(proc, loopCt), loopCt);
            _stderrLoop = Task.Run(() => ReadStderrLoopAsync(proc, loopCt), loopCt);

            using var readyTimeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            readyTimeoutCts.CancelAfter(TimeSpan.FromSeconds(30));
            await _readyTcs.Task.WaitAsync(readyTimeoutCts.Token).ConfigureAwait(false);
        }
        finally
        {
            _lifecycleLock.Release();
        }
    }

    private async Task SendCommandAsync(TtsWorkerCommand command, CancellationToken cancellationToken)
    {
        var proc = _process;
        if (proc is null || proc.HasExited)
        {
            return;
        }

        var json = JsonSerializer.Serialize(command, AionaWorkersJsonContext.Default.TtsWorkerCommand);
        await proc.StandardInput.WriteLineAsync(json.AsMemory(), cancellationToken).ConfigureAwait(false);
        await proc.StandardInput.FlushAsync(cancellationToken).ConfigureAwait(false);
    }

    private async Task ReadStdoutLoopAsync(Process proc, CancellationToken ct)
    {
        try
        {
            while (!ct.IsCancellationRequested)
            {
                var line = await proc.StandardOutput.ReadLineAsync(ct).ConfigureAwait(false);
                if (line is null)
                {
                    break;
                }

                if (string.IsNullOrWhiteSpace(line))
                {
                    continue;
                }

                TtsWorkerWireMessage? msg = null;
                try
                {
                    msg = JsonSerializer.Deserialize(line, AionaWorkersJsonContext.Default.TtsWorkerWireMessage);
                }
                catch (JsonException)
                {
                    _log.Debug("Ignored non-JSON stdout from Python TTS worker: {Line}", line);
                    continue;
                }

                if (msg?.Type is null)
                {
                    continue;
                }

                switch (msg.Type)
                {
                    case "ready":
                        _supervisor?.ReportStatus(WorkerIdName, WorkerState.Healthy, "Python TTS worker ready");
                        _readyTcs?.TrySetResult(true);
                        break;

                    case "telemetry":
                        Action<CoronaTelemetry>? cb;
                        lock (_pendingGate)
                        {
                            cb = _activeTelemetryCallback;
                        }

                        if (cb is not null)
                        {
                            var bands = msg.Bands is { Length: 24 } ? msg.Bands : new float[24];
                            cb(new CoronaTelemetry(
                                msg.Level ?? 0.0,
                                msg.Dbfs ?? -120.0,
                                bands,
                                msg.Speaking ?? false));
                        }
                        break;

                    case "done":
                        _supervisor?.ReportStatus(
                            WorkerIdName,
                            WorkerState.Healthy,
                            $"Spoke {msg.DurationSec ?? 0:F2}s ({msg.Voice ?? _options.DefaultVoice})");
                        lock (_pendingGate)
                        {
                            _activeSpeakTcs?.TrySetResult(true);
                        }
                        break;

                    case "error":
                        _supervisor?.ReportStatus(WorkerIdName, WorkerState.Degraded, msg.Message ?? "TTS error");
                        lock (_pendingGate)
                        {
                            _activeSpeakTcs?.TrySetException(
                                new InvalidOperationException(msg.Message ?? "Python TTS synthesis failed."));
                        }
                        break;
                }
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "Python TTS stdout reader stopped unexpectedly");
        }
        finally
        {
            _readyTcs?.TrySetException(new InvalidOperationException("Python TTS worker exited before becoming ready."));
            lock (_pendingGate)
            {
                _activeSpeakTcs?.TrySetResult(false);
            }
        }
    }

    private async Task ReadStderrLoopAsync(Process proc, CancellationToken ct)
    {
        try
        {
            while (!ct.IsCancellationRequested)
            {
                var line = await proc.StandardError.ReadLineAsync(ct).ConfigureAwait(false);
                if (line is null)
                {
                    break;
                }

                if (!string.IsNullOrWhiteSpace(line))
                {
                    _log.Debug("[TTS Python] {Line}", line);
                }
            }
        }
        catch (OperationCanceledException)
        {
        }
    }

    private void CleanupProcessLocked()
    {
        try
        {
            _processCts?.Cancel();
            if (_process is { HasExited: false })
            {
                _process.Kill(entireProcessTree: true);
            }
        }
        catch
        {
        }

        _process?.Dispose();
        _process = null;
        _processCts?.Dispose();
        _processCts = null;
    }

    public async ValueTask DisposeAsync()
    {
        await _lifecycleLock.WaitAsync().ConfigureAwait(false);
        try
        {
            if (_process is { HasExited: false })
            {
                try
                {
                    await SendCommandAsync(new TtsWorkerCommand("shutdown"), CancellationToken.None).ConfigureAwait(false);
                }
                catch
                {
                }
            }

            CleanupProcessLocked();
            if (_stdoutLoop is not null)
            {
                await _stdoutLoop.ConfigureAwait(false);
            }

            if (_stderrLoop is not null)
            {
                await _stderrLoop.ConfigureAwait(false);
            }
        }
        finally
        {
            _lifecycleLock.Release();
            _speakLock.Dispose();
            _lifecycleLock.Dispose();
        }
    }
}
