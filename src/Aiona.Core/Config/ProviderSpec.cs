using System.Text.Json.Serialization;

namespace Aiona.Core.Config;

public sealed record ProviderSpec(
    string Id,
    [property: JsonPropertyName("display_name")] string DisplayName,
    string Category,
    string Deployment,
    string Protocol,
    [property: JsonPropertyName("auth_required")] bool AuthRequired,
    [property: JsonPropertyName("auth_method")] string AuthMethod,
    [property: JsonPropertyName("privacy_tier")] string PrivacyTier,
    ProviderCapabilities Capabilities,
    [property: JsonPropertyName("default_timeout_seconds")] int DefaultTimeoutSeconds,
    string Notes);
