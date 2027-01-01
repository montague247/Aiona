using System.Text.Json.Serialization;

namespace Aiona.Tools.Registry;

[JsonSourceGenerationOptions(DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(McpServerDefinition))]
[JsonSerializable(typeof(McpToolMetadata))]
public sealed partial class AionaToolsJsonContext : JsonSerializerContext;
