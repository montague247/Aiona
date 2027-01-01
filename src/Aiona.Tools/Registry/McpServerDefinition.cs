namespace Aiona.Tools.Registry;

public sealed record McpServerDefinition(
    string ServerId,
    string Transport,
    bool Enabled = true);
