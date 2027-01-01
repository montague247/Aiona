namespace Aiona.Workers.Runtime;

public sealed record WakewordWorkerOptions(
    string RepoRoot,
    string PythonExecutablePath,
    string ModelNameOrPath = "aiona",
    string ModelsDirectory = "models/wakeword",
    double Threshold = 0.5,
    double DebounceSeconds = 2.0,
    string NodeId = "local",
    string Room = "default");
