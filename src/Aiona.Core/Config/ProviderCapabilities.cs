using System.Text.Json.Serialization;

namespace Aiona.Core.Config;

public sealed record ProviderCapabilities(
    bool Chat,
    bool Streaming,
    [property: JsonPropertyName("tool_calling")] bool ToolCalling,
    [property: JsonPropertyName("structured_output")] bool StructuredOutput,
    bool Embeddings,
    bool Vision,
    [property: JsonPropertyName("audio_input")] bool AudioInput,
    [property: JsonPropertyName("audio_output")] bool AudioOutput);
