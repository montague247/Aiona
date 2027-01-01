using Microsoft.Extensions.Logging;
using Serilog;
using Serilog.Events;
using Serilog.Extensions.Logging;

namespace Aiona.Core.Logging;

/// <summary>Programmatic, NativeAOT-compatible Serilog bootstrap for all Aiona executables and services.</summary>
public static class AionaLogging
{
    private const string ConsoleTemplate =
        "[{Timestamp:HH:mm:ss} {Level:u3}] [{SourceContext}] {Message:lj}{NewLine}{Exception}";

    private const string FileTemplate =
        "{Timestamp:yyyy-MM-dd HH:mm:ss.fff zzz} [{Level:u3}] [{SourceContext}] {Message:lj}{NewLine}{Exception}";

    public static Serilog.ILogger CreateLogger(
        LogEventLevel minLevel = LogEventLevel.Information,
        string? logFilePath = null)
    {
        var config = new LoggerConfiguration()
            .MinimumLevel.Is(minLevel)
            .MinimumLevel.Override("Microsoft", LogEventLevel.Warning)
            .Enrich.FromLogContext()
            .WriteTo.Console(outputTemplate: ConsoleTemplate);

        if (!string.IsNullOrWhiteSpace(logFilePath))
        {
            var dir = Path.GetDirectoryName(logFilePath);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }

            config.WriteTo.File(
                path: logFilePath,
                rollingInterval: RollingInterval.Day,
                retainedFileCountLimit: 14,
                outputTemplate: FileTemplate);
        }

        return config.CreateLogger();
    }

    public static void ConfigureGlobalLogger(
        LogEventLevel minLevel = LogEventLevel.Information,
        string? logFilePath = null)
    {
        Log.Logger = CreateLogger(minLevel, logFilePath);
    }

    public static ILoggerFactory CreateLoggerFactory(Serilog.ILogger logger) =>
        new SerilogLoggerFactory(logger, dispose: false);
}
