using System.Text.Json.Serialization;

namespace Aiona.Core.Config;

public sealed record PrivacyTierSpec(
    string Label,
    [property: JsonPropertyName("data_leaves_host")] bool DataLeavesHost,
    [property: JsonPropertyName("allowed_for_private_memory")] bool AllowedForPrivateMemory,
    [property: JsonPropertyName("pii_redaction_required")] bool PiiRedactionRequired);

public sealed record ProviderCapabilities(
    bool Chat,
    bool Streaming,
    [property: JsonPropertyName("tool_calling")] bool ToolCalling,
    [property: JsonPropertyName("structured_output")] bool StructuredOutput,
    bool Embeddings,
    bool Vision,
    [property: JsonPropertyName("audio_input")] bool AudioInput,
    [property: JsonPropertyName("audio_output")] bool AudioOutput);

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

public sealed record ModelPricingSpec(
    string Currency,
    [property: JsonPropertyName("input_per_1m_tokens")] double InputPer1MTokens,
    [property: JsonPropertyName("output_per_1m_tokens")] double OutputPer1MTokens);

public sealed record ModelResourceSpec(
    [property: JsonPropertyName("min_ram_gb")] int MinRamGb,
    [property: JsonPropertyName("recommended_ram_gb")] int RecommendedRamGb,
    [property: JsonPropertyName("min_vram_gb")] int MinVramGb,
    [property: JsonPropertyName("hardware_targets")] IReadOnlyList<string> HardwareTargets);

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

public sealed record ModelRef(string Provider, string Model);

public sealed record RoutingProfileSpec(
    string Description,
    ModelRef Primary,
    IReadOnlyList<ModelRef> Fallbacks,
    [property: JsonPropertyName("allowed_privacy_tiers")] IReadOnlyList<string> AllowedPrivacyTiers,
    [property: JsonPropertyName("max_first_token_ms")] int MaxFirstTokenMs);

public sealed record AiRegistryDocument(
    [property: JsonPropertyName("schema_version")] string SchemaVersion,
    [property: JsonPropertyName("registry_name")] string RegistryName,
    string Description,
    [property: JsonPropertyName("privacy_tiers")] Dictionary<string, PrivacyTierSpec> PrivacyTiers,
    IReadOnlyList<ProviderSpec> Providers,
    IReadOnlyList<ModelSpec> Models,
    [property: JsonPropertyName("routing_profiles")] Dictionary<string, RoutingProfileSpec> RoutingProfiles);

/// <summary>Root runtime configuration for Aiona.Brain and Aiona.Host.</summary>
public sealed record BrainOptions(
    double InactivityTimeoutSeconds = 60.0,
    bool StartInStandby = true,
    string PrimaryOllamaModel = "gpt-oss:20b",
    string FastRouterModel = "qwen3:4b",
    string EmbeddingModel = "bge-m3",
    string OllamaBaseUrl = "http://127.0.0.1:11434",
    string WakewordModel = "aiona",
    string SttModel = "whisper-base",
    string TtsVoice = "chatterbox-v3:de",
    string SqliteMemoryPath = "data/aiona_memory.db",
    int EpisodicRecallLimit = 6,
    int SemanticRecallLimit = 8,
    int HistoryTurns = 10,
    int MaxToolsPerTurn = 10,
    bool AllowCloudFallback = false);
