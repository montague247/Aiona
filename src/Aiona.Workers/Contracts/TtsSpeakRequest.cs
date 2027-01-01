namespace Aiona.Workers.Contracts;

public sealed record TtsSpeakRequest(
    string TurnId,
    string Text,
    string VoiceSpec,
    string Language,
    double LengthScale = 1.0,
    string? ChatterboxPrompt = null,
    double Exaggeration = 0.5,
    double CfgWeight = 0.5,
    double Temperature = 0.8);
