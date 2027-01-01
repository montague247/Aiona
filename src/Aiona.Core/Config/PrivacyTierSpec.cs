using System.Text.Json.Serialization;

namespace Aiona.Core.Config;

public sealed record PrivacyTierSpec(
    string Label,
    [property: JsonPropertyName("data_leaves_host")] bool DataLeavesHost,
    [property: JsonPropertyName("allowed_for_private_memory")] bool AllowedForPrivateMemory,
    [property: JsonPropertyName("pii_redaction_required")] bool PiiRedactionRequired);
