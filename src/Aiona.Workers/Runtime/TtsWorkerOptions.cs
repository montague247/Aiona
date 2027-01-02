namespace Aiona.Workers.Runtime;

/// <summary>Configuration for <see cref="PythonTtsWorker"/> launching <c>python -m tts --worker</c>.</summary>
public sealed record TtsWorkerOptions(
    string RepoRoot,
    string PythonExecutablePath,
    string DefaultVoice = "chatterbox-v3:de");
