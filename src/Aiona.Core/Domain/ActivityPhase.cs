namespace Aiona.Core.Domain;

/// <summary>Fine-grained activity phase reported to UI clients and telemetry.</summary>
public enum ActivityPhase
{
    Idle,
    Listening,
    Transcribing,
    Thinking,
    Speaking,
    Registering
}
