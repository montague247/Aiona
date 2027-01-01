namespace Aiona.Core.Domain;

/// <summary>Operational mode of the central Aiona Brain state machine.</summary>
public enum BrainMode
{
    Standby,
    ActiveListening,
    Thinking,
    Speaking,
    Registering
}
