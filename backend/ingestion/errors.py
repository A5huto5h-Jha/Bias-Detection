# Har ingestion error ka base class, jisme user-readable message aur HTTP status hota hai
class IngestionError(Exception):
    def __init__(self, message: str, *, user_message: str | None = None, status_code: int = 422):
        super().__init__(message)
        self.user_message = user_message or message
        self.status_code = status_code


# 1. SSRF ya robots.txt violation error (Hour 1)
class UnsafeUrlError(IngestionError):
    def __init__(self, message: str, *, user_message: str | None = None):
        super().__init__(
            message,
            user_message=user_message or "This URL cannot be fetched due to security or robots.txt restrictions.",
            status_code=403,
        )


# 2. Redirect limit exceed hone par (Hour 4)
class TooManyRedirectsError(IngestionError):
    def __init__(self, url: str, max_redirects: int):
        super().__init__(
            f"Exceeded maximum of {max_redirects} redirects while fetching {url}",
            user_message=f"The article link redirected too many times (more than {max_redirects} hops) and could not be reached.",
            status_code=502,
        )


# 3. Target website se 4xx ya 5xx error aane par (Hour 4)
class UpstreamHttpError(IngestionError):
    def __init__(self, url: str, upstream_status: int):
        super().__init__(
            f"Upstream server returned HTTP {upstream_status} for {url}",
            user_message=f"The source website returned an error (HTTP {upstream_status}) when trying to load this page.",
            status_code=502,
        )


# 4. HTML ke alawa PDF, image, ya binary file milne par (Hour 4)
class UnsupportedContentTypeError(IngestionError):
    def __init__(self, url: str, content_type: str):
        super().__init__(
            f"Unsupported Content-Type '{content_type}' at {url}",
            user_message=f"This link points to '{content_type}', which is not a readable web article.",
            status_code=415,
        )


# 5. Response size limit (e.g., 5 MB) cross hone par (Hour 1)
class ResponseTooLargeError(IngestionError):
    def __init__(self, url: str, max_bytes: int):
        super().__init__(
            f"Response from {url} exceeded {max_bytes} bytes limit",
            user_message="The target webpage is too large to process safely.",
            status_code=413,
        )


# 6. Paywall detect hone par — hamesha 'partial' mark karte hain, kabhi bypass nahi karte (Hour 4)
class PaywallDetectedError(IngestionError):
    def __init__(self, url: str, partial_text: str = ""):
        self.partial_text = partial_text
        super().__init__(
            f"Paywall detected at {url}; marking extraction as partial without bypassing.",
            user_message="This article appears to be behind a paywall. Only the publicly visible preview was analyzed.",
            status_code=206,
        )


# 7. Network timeout ya transport error aane par
class UpstreamTimeoutError(IngestionError):
    def __init__(self, url: str, detail: str = ""):
        super().__init__(
            f"Timed out or failed connecting to {url}: {detail or 'request timed out'}",
            user_message="The source website took too long to respond or closed the connection.",
            status_code=504,
        )