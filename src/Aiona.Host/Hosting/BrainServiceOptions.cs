using Charon.Hosting;

namespace Aiona.Host;

internal sealed class BrainServiceOptions(string configPath) : IServiceOptions
{
    public string ConfigPath => configPath;
}
