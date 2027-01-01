using System.Text.Json.Serialization;

namespace Aiona.Core.Config;

public sealed record ModelSpec(
    string Id,
    [property: JsonPropertyName("display_name")] string DisplayName,
    string Provider,
    string Family,
    string Modality,
    IReadOnlyList<string> Roles,
    IReadOnlyList<string> Languages,
    [property: JsonPropertyName("context_window_tokens")] int? ContextWindowTokens,
    [property: JsonPropertyName("max_output_tokens")] int? MaxOutputTokens,
    [property: JsonPropertyName("embedding_dimensions")] int? EmbeddingDimensions,
    [property: JsonPropertyName("parameter_size")] string ParameterSize,
    string Quantization,
    [property: JsonPropertyName("resource_requirements")] ModelResourceSpec? ResourceRequirements,
    [property: JsonPropertyName("latency_profile")] string LatencyProfile,
    [property: JsonPropertyName("quality_tier")] string QualityTier,
    ModelPricingSpec Pricing,
    [property: JsonPropertyName("privacy_tier")] string PrivacyTier,
    string License,
    string Status);
