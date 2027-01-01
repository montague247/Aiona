using System.Text.Json.Serialization;

namespace Aiona.Core.Config;

public sealed record ModelResourceSpec(
    [property: JsonPropertyName("min_ram_gb")] int MinRamGb,
    [property: JsonPropertyName("recommended_ram_gb")] int RecommendedRamGb,
    [property: JsonPropertyName("min_vram_gb")] int MinVramGb,
    [property: JsonPropertyName("hardware_targets")] IReadOnlyList<string> HardwareTargets);
