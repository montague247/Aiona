namespace Aiona.Tools.Builtins;

public sealed record RegisterSpeakerToolOptions(
    string ProfilesPath = "models/speaker/profiles.json",
    string RecordingsDirectory = "models/speaker/recordings",
    string DefaultLanguage = "en",
    int DefaultSampleCount = 4);
