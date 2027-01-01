using Aiona.Core.Config;

namespace Aiona.Llm.Abstractions;

public sealed record ModelRouteSelection(
    string LogicalRole,
    ModelSpec Model,
    ProviderSpec Provider);
