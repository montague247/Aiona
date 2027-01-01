namespace Aiona.Workers.Runtime;

public sealed record WakewordWorkerOptions(
    string RepoRoot,
    string PythonExecutablePath,
    string ModelNameOrPath = "aiona",
    string ModelsDirectory = "models/wakeword",
    double Threshold = 0.5,
    double DebounceSeconds = 2.0,
    string NodeId = "local",
    string Room = "default",
    bool ArchiveAudio = false,
    string ArchiveDirectory = "data/audio_archive",
    double ArchivePreRollSeconds = 2.0,
    string EnvironmentName = "Production",
    bool IdentifySpeakerOnWakeword = true,
    string SpeakerModel = "wespeaker-resnet34-lm",
    string SpeakerModelsDirectory = "models/speaker",
    string SpeakerProfilesPath = "models/speaker/profiles.json",
    double SpeakerThreshold = 0.55,
    double SpeakerMinMargin = 0.03);
