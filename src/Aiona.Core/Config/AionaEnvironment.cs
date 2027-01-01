namespace Aiona.Core.Config;

/// <summary>Resolves runtime environment flags across ASPNETCORE_ENVIRONMENT, DOTNET_ENVIRONMENT, and AIONA_ENV.</summary>
public static class AionaEnvironment
{
    public static string GetEnvironmentName(string? explicitEnvironmentName = null)
    {
        var raw = !string.IsNullOrWhiteSpace(explicitEnvironmentName)
            ? explicitEnvironmentName
            : Environment.GetEnvironmentVariable("ASPNETCORE_ENVIRONMENT")
              ?? Environment.GetEnvironmentVariable("DOTNET_ENVIRONMENT")
              ?? Environment.GetEnvironmentVariable("AIONA_ENV");

        return string.IsNullOrWhiteSpace(raw) ? "Production" : raw.Trim();
    }

    public static bool IsDevelopment(string? explicitEnvironmentName = null) =>
        IsDevelopmentName(GetEnvironmentName(explicitEnvironmentName));

    public static bool IsDevelopmentName(string? environmentName)
    {
        if (string.IsNullOrWhiteSpace(environmentName))
        {
            return false;
        }

        var normalized = environmentName.Trim();
        return normalized.Equals("Development", StringComparison.OrdinalIgnoreCase)
               || normalized.Equals("dev", StringComparison.OrdinalIgnoreCase);
    }
}
