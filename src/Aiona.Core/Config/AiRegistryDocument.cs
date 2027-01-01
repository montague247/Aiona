using System.Text.Json.Serialization;

namespace Aiona.Core.Config;

public sealed record AiRegistryDocument(
    [property: JsonPropertyName("schema_version")] string SchemaVersion,
    [property: JsonPropertyName("registry_name")] string RegistryName,
    string Description,
    [property: JsonPropertyName("privacy_tiers")] Dictionary<string, PrivacyTierSpec> PrivacyTiers,
    IReadOnlyList<ProviderSpec> Providers,
    IReadOnlyList<ModelSpec> Models,
    [property: JsonPropertyName("routing_profiles")] Dictionary<string, RoutingProfileSpec> RoutingProfiles);
