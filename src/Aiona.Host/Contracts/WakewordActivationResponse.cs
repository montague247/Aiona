using Aiona.Core.Domain;

namespace Aiona.Host;

public sealed record WakewordActivationResponse(
    BrainStateSnapshot State,
    TurnResponse? Turn = null);
