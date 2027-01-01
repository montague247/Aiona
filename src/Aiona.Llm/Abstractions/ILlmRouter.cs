namespace Aiona.Llm.Abstractions;

public interface ILlmRouter
{
    ModelRouteSelection ResolveRoute(string logicalRole, bool includesPrivateMemory, bool allowCloudFallback);
}
