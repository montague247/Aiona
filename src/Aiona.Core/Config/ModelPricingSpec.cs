using System.Text.Json.Serialization;

namespace Aiona.Core.Config;

public sealed record ModelPricingSpec(
    string Currency,
    [property: JsonPropertyName("input_per_1m_tokens")] double InputPer1MTokens,
    [property: JsonPropertyName("output_per_1m_tokens")] double OutputPer1MTokens);
