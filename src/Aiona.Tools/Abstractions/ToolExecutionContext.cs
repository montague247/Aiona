using Aiona.Core.Domain;

namespace Aiona.Tools.Abstractions;

public sealed record ToolExecutionContext(
    string TurnId,
    string SessionId,
    string Room,
    SpeakerIdentity Speaker,
    string? ConfirmationNonce = null);
