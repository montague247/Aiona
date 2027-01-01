namespace Aiona.Core.Domain;

/// <summary>Immutable context representing one user turn entering the Brain pipeline.</summary>
public sealed record TurnContext(
    string TurnId,
    string SessionId,
    string NodeId,
    string Room,
    string Language,
    string Utterance,
    SpeakerIdentity Speaker,
    bool IsVoiceTurn,
    DateTimeOffset ReceivedAtUtc);
