using System.Net;
using System.Net.Http.Headers;
using System.Text;

namespace Aiona.Tests;

internal sealed class FakeHttpMessageHandler : HttpMessageHandler
{
    private readonly Func<HttpRequestMessage, byte[], HttpResponseMessage> _responder;

    public FakeHttpMessageHandler(Func<HttpRequestMessage, byte[], HttpResponseMessage> responder)
    {
        _responder = responder;
    }

    public HttpMethod? LastMethod { get; private set; }
    public Uri? LastUri { get; private set; }
    public AuthenticationHeaderValue? LastAuthorization { get; private set; }
    public byte[] LastRequestBody { get; private set; } = [];
    public string LastRequestBodyText { get; private set; } = string.Empty;

    protected override async Task<HttpResponseMessage> SendAsync(
        HttpRequestMessage request,
        CancellationToken cancellationToken)
    {
        LastMethod = request.Method;
        LastUri = request.RequestUri;
        LastAuthorization = request.Headers.Authorization;

        if (request.Content is not null)
        {
            LastRequestBody = await request.Content.ReadAsByteArrayAsync(cancellationToken).ConfigureAwait(false);
            LastRequestBodyText = Encoding.UTF8.GetString(LastRequestBody);
        }

        return _responder(request, LastRequestBody);
    }

    public static HttpResponseMessage JsonResponse(string json, HttpStatusCode status = HttpStatusCode.OK) =>
        new(status)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json"),
        };
}
