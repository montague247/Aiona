using Aiona.Core.Logging;

namespace Aiona.Tests;

public sealed class AionaBannerTests
{
    [Fact]
    public void ReadAndPrint_LoadsEmbeddedBannerResource_AndWritesContents()
    {
        var content = AionaBanner.ReadBannerText();
        Assert.NotNull(content);
        Assert.Contains("___", content);
        Assert.Contains("/ _ \\", content);

        using var sw = new StringWriter();
        var printed = AionaBanner.Print(sw, useColor: false);
        Assert.True(printed);
        var rendered = sw.ToString();
        Assert.Contains(content, rendered);
    }

    [Fact]
    public void Print_ReturnsFalseWhenExplicitBannerPathDoesNotExist()
    {
        using var sw = new StringWriter();
        var printed = AionaBanner.Print(
            sw,
            Path.Combine(Path.GetTempPath(), $"missing_banner_{Guid.NewGuid():N}"),
            useColor: false);
        Assert.False(printed);
        Assert.Equal(string.Empty, sw.ToString());
    }
}
