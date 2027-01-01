using System.Runtime.InteropServices;

namespace Aiona.Core.Platform;

/// <summary>Cross-platform runtime descriptor covering Windows, macOS, Linux, and Raspberry Pi OS.</summary>
public enum AionaPlatformKind
{
    Windows,
    MacOs,
    Linux,
    RaspberryPiOs,
    Unknown
}

/// <summary>Cross-platform hardware/path/IPC helper tuned for Desktop, Server, and Raspberry Pi SBCs.</summary>
public sealed record PlatformEnvironmentInfo(
    AionaPlatformKind Platform,
    Architecture Architecture,
    string OsDescription,
    bool IsRaspberryPi,
    string? DeviceModel,
    int ProcessorCount,
    bool IsArmConstrained,
    string DefaultWorkerPythonRelativePath,
    string DefaultIpcDirectory)
{
    public static PlatformEnvironmentInfo Detect()
    {
        var arch = RuntimeInformation.OSArchitecture;
        var osDesc = RuntimeInformation.OSDescription;
        var isArm = arch is Architecture.Arm or Architecture.Arm64;

        AionaPlatformKind kind;
        bool isRpi = false;
        string? deviceModel = null;

        if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
        {
            kind = AionaPlatformKind.Windows;
        }
        else if (RuntimeInformation.IsOSPlatform(OSPlatform.OSX))
        {
            kind = AionaPlatformKind.MacOs;
        }
        else if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
        {
            deviceModel = TryReadTrimmed("/proc/device-tree/model");
            var osRelease = TryReadTrimmed("/etc/os-release") ?? string.Empty;
            isRpi = (deviceModel?.Contains("Raspberry Pi", StringComparison.OrdinalIgnoreCase) ?? false)
                    || osRelease.Contains("Raspbian", StringComparison.OrdinalIgnoreCase)
                    || osRelease.Contains("Raspberry Pi", StringComparison.OrdinalIgnoreCase);
            kind = isRpi ? AionaPlatformKind.RaspberryPiOs : AionaPlatformKind.Linux;
        }
        else
        {
            kind = AionaPlatformKind.Unknown;
        }

        string pythonRel = kind == AionaPlatformKind.Windows
            ? Path.Combine(".venv", "Scripts", "python.exe")
            : Path.Combine(".venv", "bin", "python");

        string ipcDir = kind == AionaPlatformKind.Windows
            ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Aiona", "run")
            : Path.Combine(Path.GetTempPath(), "aiona-run");

        return new PlatformEnvironmentInfo(
            Platform: kind,
            Architecture: arch,
            OsDescription: osDesc,
            IsRaspberryPi: isRpi,
            DeviceModel: deviceModel,
            ProcessorCount: Environment.ProcessorCount,
            IsArmConstrained: isRpi || (kind == AionaPlatformKind.Linux && isArm && Environment.ProcessorCount <= 4),
            DefaultWorkerPythonRelativePath: pythonRel,
            DefaultIpcDirectory: ipcDir);
    }

    /// <summary>Builds a cross-platform worker endpoint string (Named Pipe on Windows, UDS on POSIX).</summary>
    public string CreateWorkerEndpoint(string workerName)
    {
        var safeName = workerName.Trim().ToLowerInvariant().Replace(' ', '-');
        if (Platform == AionaPlatformKind.Windows)
        {
            return $"pipe://aiona-{safeName}";
        }

        return Path.Combine(DefaultIpcDirectory, $"{safeName}.sock");
    }

    private static string? TryReadTrimmed(string filePath)
    {
        try
        {
            if (!File.Exists(filePath))
            {
                return null;
            }

            return File.ReadAllText(filePath).Trim('\0', ' ', '\r', '\n');
        }
        catch
        {
            return null;
        }
    }
}
