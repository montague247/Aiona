using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Aiona.Tools.Abstractions;
using Aiona.Workers.Contracts;
using Aiona.Workers.Json;
using Serilog;

namespace Aiona.Workers.Runtime;

/// <summary>Executes speaker voice enrollment via Python services/speaker/register.py.</summary>
public sealed class PythonSpeakerEnrollmentExecutor : ISpeakerEnrollmentExecutor
{
    private readonly string _repoRoot;
    private readonly string _pythonExecutablePath;
    private readonly Action? _onProfilesChanged;
    private readonly ILogger _log = Log.ForContext<PythonSpeakerEnrollmentExecutor>();

    public PythonSpeakerEnrollmentExecutor(
        string repoRoot,
        string pythonExecutablePath,
        Action? onProfilesChanged = null)
    {
        _repoRoot = repoRoot;
        _pythonExecutablePath = pythonExecutablePath;
        _onProfilesChanged = onProfilesChanged;
    }

    public async Task<SpeakerEnrollmentOutcome> EnrollAsync(
        SpeakerEnrollmentRequest request,
        CancellationToken cancellationToken = default)
    {
        var servicesDir = Path.Combine(_repoRoot, "services");
        var profilesPath = Path.IsPathRooted(request.ProfilesPath)
            ? request.ProfilesPath
            : Path.Combine(_repoRoot, request.ProfilesPath);
        var recordingsDir = Path.IsPathRooted(request.RecordingsDirectory)
            ? request.RecordingsDirectory
            : Path.Combine(_repoRoot, request.RecordingsDirectory);

        var startInfo = new ProcessStartInfo
        {
            FileName = _pythonExecutablePath,
            WorkingDirectory = _repoRoot,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        startInfo.ArgumentList.Add("-m");
        startInfo.ArgumentList.Add("speaker");
        startInfo.ArgumentList.Add("register");
        startInfo.ArgumentList.Add(request.Name);
        startInfo.ArgumentList.Add("--speaker-id");
        startInfo.ArgumentList.Add(request.SpeakerId);
        startInfo.ArgumentList.Add("--language");
        startInfo.ArgumentList.Add(request.Language);
        startInfo.ArgumentList.Add("--profiles");
        startInfo.ArgumentList.Add(profilesPath);
        startInfo.ArgumentList.Add("--recordings-dir");
        startInfo.ArgumentList.Add(recordingsDir);
        startInfo.ArgumentList.Add("--samples");
        startInfo.ArgumentList.Add(request.SampleCount.ToString(CultureInfo.InvariantCulture));
        startInfo.ArgumentList.Add("--replace");
        startInfo.ArgumentList.Add("--no-wait");
        startInfo.ArgumentList.Add("--json");

        if (request.AudioFiles.Count > 0)
        {
            startInfo.ArgumentList.Add("--from-files");
            foreach (var file in request.AudioFiles)
            {
                startInfo.ArgumentList.Add(file);
            }
        }

        var existingPythonPath = Environment.GetEnvironmentVariable("PYTHONPATH");
        startInfo.Environment["PYTHONPATH"] = string.IsNullOrWhiteSpace(existingPythonPath)
            ? servicesDir
            : $"{servicesDir}{Path.PathSeparator}{existingPythonPath}";

        using var process = Process.Start(startInfo)
            ?? throw new InvalidOperationException($"Failed to launch Python speaker registration tool '{_pythonExecutablePath}'.");

        var stdoutTask = process.StandardOutput.ReadToEndAsync(cancellationToken);
        var stderrTask = process.StandardError.ReadToEndAsync(cancellationToken);
        await process.WaitForExitAsync(cancellationToken);

        var stdout = await stdoutTask;
        var stderr = await stderrTask;
        if (process.ExitCode != 0)
        {
            var err = string.IsNullOrWhiteSpace(stderr) ? $"Speaker registration exited with code {process.ExitCode}." : stderr.Trim();
            _log.Warning("Speaker enrollment failed for {Name} ({SpeakerId}): {Error}", request.Name, request.SpeakerId, err);
            return new SpeakerEnrollmentOutcome(false, request.SpeakerId, 0, profilesPath, err);
        }

        var jsonLine = stdout
            .Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .LastOrDefault(line => line.StartsWith('{'));

        if (jsonLine is not null)
        {
            var parsed = JsonSerializer.Deserialize(jsonLine, AionaWorkersJsonContext.Default.PythonSpeakerRegistrationJsonResult);
            if (parsed is not null)
            {
                _onProfilesChanged?.Invoke();
                return new SpeakerEnrollmentOutcome(
                    true,
                    string.IsNullOrWhiteSpace(parsed.SpeakerId) ? request.SpeakerId : parsed.SpeakerId,
                    parsed.Samples ?? request.AudioFiles.Count,
                    string.IsNullOrWhiteSpace(parsed.ProfilesPath) ? profilesPath : parsed.ProfilesPath);
            }
        }

        _onProfilesChanged?.Invoke();
        return new SpeakerEnrollmentOutcome(true, request.SpeakerId, request.AudioFiles.Count, profilesPath);
    }
}
