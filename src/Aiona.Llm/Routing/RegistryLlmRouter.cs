using Aiona.Core.Config;
using Aiona.Llm.Abstractions;

namespace Aiona.Llm.Routing;

/// <summary>Resolves AI registry routing profiles while strictly enforcing privacy boundaries.</summary>
public sealed class RegistryLlmRouter : ILlmRouter
{
    private readonly AiRegistryDocument _registry;

    public RegistryLlmRouter(AiRegistryDocument registry)
    {
        _registry = registry;
    }

    public ModelRouteSelection ResolveRoute(string logicalRole, bool includesPrivateMemory, bool allowCloudFallback)
    {
        if (!_registry.RoutingProfiles.TryGetValue(logicalRole, out var profile))
        {
            throw new InvalidOperationException($"Unknown routing profile '{logicalRole}' in AI registry.");
        }

        var candidates = new List<ModelRef> { profile.Primary };
        candidates.AddRange(profile.Fallbacks);

        foreach (var candidate in candidates)
        {
            var provider = _registry.Providers.FirstOrDefault(p =>
                string.Equals(p.Id, candidate.Provider, StringComparison.OrdinalIgnoreCase));
            var model = _registry.Models.FirstOrDefault(m =>
                string.Equals(m.Provider, candidate.Provider, StringComparison.OrdinalIgnoreCase) &&
                string.Equals(m.Id, candidate.Model, StringComparison.OrdinalIgnoreCase));

            if (provider is null || model is null)
            {
                continue;
            }

            if (!_registry.PrivacyTiers.TryGetValue(model.PrivacyTier, out var tier))
            {
                continue;
            }

            if (string.Equals(model.PrivacyTier, "external_cloud", StringComparison.OrdinalIgnoreCase) && !allowCloudFallback)
            {
                continue;
            }

            if (includesPrivateMemory && !tier.AllowedForPrivateMemory)
            {
                continue;
            }

            return new ModelRouteSelection(logicalRole, model, provider);
        }

        throw new InvalidOperationException(
            $"No eligible model found for role '{logicalRole}' matching privacy constraints (privateMemory={includesPrivateMemory}, cloud={allowCloudFallback}).");
    }
}
