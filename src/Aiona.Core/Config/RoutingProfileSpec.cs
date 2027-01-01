using System.Text.Json.Serialization;

namespace Aiona.Core.Config;

public sealed record RoutingProfileSpec(
    string Description,
    ModelRef Primary,
    IReadOnlyList<ModelRef> Fallbacks,
    [property: JsonPropertyName("allowed_privacy_tiers")] IReadOnlyList<string> AllowedPrivacyTiers,
    [property: JsonPropertyName("max_first_token_ms")] int MaxFirstTokenMs);
