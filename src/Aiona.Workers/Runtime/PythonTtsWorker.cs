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

    private static readonly Encoding Utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
    private static readonly TimeSpan DefaultSpeakTimeout = TimeSpan.FromSeconds(180);

    private readonly TtsWorkerOptions _options;
    private readonly IWorkerSupervisor? _supervisor;
    private readonly TimeSpan _speakTimeout;
    private readonly ILogger _log = Log.ForContext<PythonTtsWorker>();

    private readonly SemaphoreSlim _speakLock = new(1, 1);
    private readonly SemaphoreSlim _lifecycleLock = new(1, 1);
    private readonly SemaphoreSlim _stdinLock = new(1, 1);
    private readonly object _pendingGate = new();

    private Process? _process;
    private Task? _stdoutLoop;
    private Task? _stderrLoop;
    private CancellationTokenSource? _processCts;
    private TaskCompletionSource<bool>? _readyTcs;
    private TaskCompletionSource<TtsWorkerWireMessage?>? _activeSpeakTcs;
    private Action<CoronaTelemetry>? _activeTelemetryCallback;
    private readonly AiArchiveStore? _aiArchive;

    public PythonTtsWorker(
        TtsWorkerOptions options,
        IWorkerSupervisor? supervisor = null,
        TimeSpan? speakTimeout = null,
        AiArchiveStore? aiArchive = null)
    {
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _supervisor = supervisor;
        _speakTimeout = speakTimeout is { TotalMilliseconds: > 0 } customTimeout
            ? customTimeout
            : DefaultSpeakTimeout;
        _aiArchive = aiArchive;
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

            var doneTcs = new TaskCompletionSource<TtsWorkerWireMessage?>(TaskCreationOptions.RunContinuationsAsynchronously);
            lock (_pendingGate)
            {
                _activeSpeakTcs = doneTcs;
                _activeTelemetryCallback = onTelemetry;
            }

            using var speakTimeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            speakTimeoutCts.CancelAfter(_speakTimeout);
            await using var reg = speakTimeoutCts.Token.Register(() => _ = StopAsync(CancellationToken.None));

            var voiceSpec = string.IsNullOrWhiteSpace(request.VoiceSpec)
                ? _options.DefaultVoice
                : request.VoiceSpec.Trim();
            var sw = Stopwatch.StartNew();
            _log.Information(
                "[TTS Speak] turn={TurnId} voice={Voice} lang={Language}: {Text}",
                request.TurnId,
                voiceSpec,
                request.Language,
                request.Text);
            var cmd = new TtsWorkerCommand(
                Cmd: "speak",
                TurnId: request.TurnId,
                Text: request.Text,
                Voice: voiceSpec,
                Language: request.Language);
            await SendCommandAsync(cmd, speakTimeoutCts.Token).ConfigureAwait(false);

            try
            {
                var doneMsg = await doneTcs.Task.WaitAsync(speakTimeoutCts.Token).ConfigureAwait(false);
                sw.Stop();
                var resolvedVoice = doneMsg?.Voice ?? voiceSpec;
                var durationSec = doneMsg?.DurationSec;
                var completed = doneMsg?.Completed ?? true;
                var audioArchivePath = doneMsg?.AudioArchivePath;
                if (!string.IsNullOrWhiteSpace(audioArchivePath))
                {
                    _log.Information("Archived TTS output audio: {AudioPath}", audioArchivePath);
                }
                _log.Information(
                    "[TTS Completed] turn={TurnId} voice={Voice} totalElapsedMs={ElapsedMs}",
                    request.TurnId,
                    resolvedVoice,
                    sw.ElapsedMilliseconds);
                await ArchiveTtsSafelyAsync(
                    request,
                    resolvedVoice,
                    durationSec,
                    completed,
                    sw.ElapsedMilliseconds,
                    audioArchivePath,
                    errorMessage: null).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested && speakTimeoutCts.IsCancellationRequested)
            {
                sw.Stop();
                _supervisor?.ReportStatus(WorkerIdName, WorkerState.Degraded, "TTS synthesis timed out");
                _log.Warning(
                    "Python TTS worker timed out after {TimeoutSeconds:F0}s for turn {TurnId}; restarting worker",
                    _speakTimeout.TotalSeconds,
                    request.TurnId);
                await ArchiveTtsSafelyAsync(
                    request,
                    voiceSpec,
                    durationSec: null,
                    completed: false,
                    sw.ElapsedMilliseconds,
                    audioArchivePath: null,
                    errorMessage: $"TTS timeout after {_speakTimeout.TotalSeconds:F0}s").ConfigureAwait(false);
                await RestartWorkerAsync().ConfigureAwait(false);
                throw new TimeoutException(
                    $"Python TTS worker timed out after {_speakTimeout.TotalSeconds:F0}s while speaking turn '{request.TurnId}'.");
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                sw.Stop();
                await ArchiveTtsSafelyAsync(
                    request,
                    voiceSpec,
                    durationSec: null,
                    completed: false,
                    sw.ElapsedMilliseconds,
                    audioArchivePath: null,
                    errorMessage: ex.Message).ConfigureAwait(false);
                throw;
            }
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
                StandardInputEncoding = Utf8NoBom,
                StandardOutputEncoding = Utf8NoBom,
                StandardErrorEncoding = Utf8NoBom,
            };

            var archiveDir = Path.IsPathRooted(_options.ArchiveDirectory)
                ? _options.ArchiveDirectory
                : Path.Combine(_options.RepoRoot, _options.ArchiveDirectory);

            startInfo.ArgumentList.Add("-u");
            startInfo.ArgumentList.Add("-m");
            startInfo.ArgumentList.Add("tts");
            startInfo.ArgumentList.Add("--worker");
            startInfo.ArgumentList.Add("--default-voice");
            startInfo.ArgumentList.Add(_options.DefaultVoice);
            startInfo.ArgumentList.Add("--audio-archive");
            startInfo.ArgumentList.Add(_options.ArchiveAudio ? "on" : "off");
            startInfo.ArgumentList.Add("--archive-dir");
            startInfo.ArgumentList.Add(archiveDir);
            startInfo.ArgumentList.Add("--node-id");
            startInfo.ArgumentList.Add(_options.NodeId);
            startInfo.ArgumentList.Add("--room");
            startInfo.ArgumentList.Add(_options.Room);

            var existingPyPath = Environment.GetEnvironmentVariable("PYTHONPATH");
            startInfo.Environment["PYTHONPATH"] = string.IsNullOrWhiteSpace(existingPyPath)
                ? servicesDir
                : $"{servicesDir}{Path.PathSeparator}{existingPyPath}";
            startInfo.Environment["PYTHONUNBUFFERED"] = "1";
            startInfo.Environment["AIONA_ENV"] = _options.EnvironmentName;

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

        var json = JsonSerializer.Serialize(command, AionaWorkersWireJsonContext.Default.TtsWorkerCommand);
        await _stdinLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (proc.HasExited)
            {
                return;
            }

            await proc.StandardInput.WriteLineAsync(json.AsMemory(), cancellationToken).ConfigureAwait(false);
            await proc.StandardInput.FlushAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _stdinLock.Release();
        }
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
                        _log.Information(
                            "[TTS Done] turn={TurnId} voice={Voice} durationSec={DurationSec:F2} completed={Completed}",
                            msg.TurnId ?? string.Empty,
                            msg.Voice ?? _options.DefaultVoice,
                            msg.DurationSec ?? 0.0,
                            msg.Completed ?? true);
                        lock (_pendingGate)
                        {
                            _activeSpeakTcs?.TrySetResult(msg);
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
                _activeSpeakTcs?.TrySetException(
                    new InvalidOperationException("Python TTS worker exited unexpectedly during speech synthesis."));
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

                if (string.IsNullOrWhiteSpace(line))
                {
                    continue;
                }

                if (IsProgressNoise(line))
                {
                    _log.Debug("[TTS Python] {Line}", line);
                }
                else if (LooksLikeErrorLine(line))
                {
                    _log.Warning("[TTS Python] {Line}", line);
                }
                else
                {
                    _log.Information("[TTS Python] {Line}", line);
                }
            }
        }
        catch (OperationCanceledException)
        {
        }
    }

    private static bool IsProgressNoise(string line) =>
        line.Contains("%|", StringComparison.Ordinal) ||
        line.Contains("it/s]", StringComparison.Ordinal);

    private static bool LooksLikeErrorLine(string line) =>
        line.Contains("error", StringComparison.OrdinalIgnoreCase) ||
        line.Contains("traceback", StringComparison.OrdinalIgnoreCase) ||
        line.Contains("exception", StringComparison.OrdinalIgnoreCase) ||
        line.Contains("critical", StringComparison.OrdinalIgnoreCase);

    private async Task ArchiveTtsSafelyAsync(
        TtsSpeakRequest request,
        string resolvedVoice,
        double? durationSec,
        bool completed,
        long elapsedMs,
        string? audioArchivePath,
        string? errorMessage)
    {
        if (_aiArchive is null || !_aiArchive.IsActive)
        {
            return;
        }

        try
        {
            await _aiArchive.RecordTtsAsync(
                new AiArchiveRecord(
                    EventId: string.Empty,
                    Kind: "tts",
                    TurnId: request.TurnId,
                    CapturedAtUtc: DateTimeOffset.UtcNow,
                    Environment: _aiArchive.EnvironmentName,
                    Source: "python_tts_worker",
                    Language: request.Language,
                    ModelId: resolvedVoice,
                    TtsVoice: resolvedVoice,
                    TtsText: request.Text,
                    TtsDurationSeconds: durationSec,
                    TtsCompleted: completed,
                    AudioArchivePath: audioArchivePath,
                    ElapsedMs: elapsedMs,
                    ErrorMessage: errorMessage),
                CancellationToken.None).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _log.Debug(ex, "Skipped AI archive write for TTS turn {TurnId}", request.TurnId);
        }
    }

    private async Task RestartWorkerAsync()
    {
        await _lifecycleLock.WaitAsync(CancellationToken.None).ConfigureAwait(false);
        try
        {
            CleanupProcessLocked();
        }
        finally
        {
            _lifecycleLock.Release();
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
            _stdinLock.Dispose();
        }
    }
}
