using System.Text;

namespace Aiona.Core.Logging;

/// <summary>
/// Loads and prints the embedded <c>BANNER</c> resource on startup for Console and Host executables.
/// </summary>
public static class AionaBanner
{
    public const string EmbeddedResourceName = "Aiona.Core.BANNER";

    /// <summary>
    /// Reads the embedded <c>BANNER</c> resource (or an explicit file path override).
    /// </summary>
    public static string? ReadBannerText(string? bannerPath = null)
    {
        string? raw;
        if (!string.IsNullOrWhiteSpace(bannerPath))
        {
            raw = File.Exists(bannerPath) ? File.ReadAllText(bannerPath, Encoding.UTF8) : null;
        }
        else
        {
            using var stream = typeof(AionaBanner).Assembly.GetManifestResourceStream(EmbeddedResourceName);
            if (stream is null)
            {
                return null;
            }

            using var reader = new StreamReader(stream, Encoding.UTF8);
            raw = reader.ReadToEnd();
        }

        var trimmed = raw?.TrimEnd('\r', '\n');
        return string.IsNullOrWhiteSpace(trimmed) ? null : trimmed;
    }

    /// <summary>
    /// Prints the embedded <c>BANNER</c> resource once at process startup.
    /// </summary>
    public static bool Print(TextWriter? output = null, string? bannerPath = null, bool? useColor = null)
    {
        var content = ReadBannerText(bannerPath);
        if (content is null)
        {
            return false;
        }

        var writer = output ?? Console.Out;
        var colorEnabled = useColor
                           ?? (ReferenceEquals(writer, Console.Out)
                               && !Console.IsOutputRedirected
                               && string.IsNullOrEmpty(Environment.GetEnvironmentVariable("NO_COLOR")));

        if (colorEnabled)
        {
            writer.Write("\u001b[36m");
            writer.WriteLine(content);
            writer.WriteLine("\u001b[0m");
        }
        else
        {
            writer.WriteLine(content);
            writer.WriteLine();
        }

        return true;
    }
}
