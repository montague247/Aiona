namespace Aiona.Tools.Builtins;

internal sealed record SpeakerRegistrationStrings(
    string AskNameFormat,
    string CalibrationIntroFormat,
    string RegisteredFormat,
    string DuplicateIdFormat,
    IReadOnlyList<string> CalibrationPhrases);
