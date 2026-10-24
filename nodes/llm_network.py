"""Keep prompt and image requests on explicitly approved LLM origins."""
import os
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

LOCAL_ORIGINS = {
    "http://127.0.0.1:11434", "http://localhost:11434", "http://ollama:11434",
    "http://host.docker.internal:11434", "http://rtx4090.pihole:11434",
    "http://192.168.10.105:11434", "http://192.168.18.64:11434",
    "http://127.0.0.1:8080", "http://localhost:8080",
}


def validate_llm_origin(url: str) -> None:
    """Extra provider origins require an operator environment setting."""
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("LLM destination must be an approved HTTP(S) origin without embedded credentials")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    origin = (parsed.scheme, parsed.hostname.lower(), port)
    allowed = LOCAL_ORIGINS | {x.strip() for x in os.environ.get("DASIWA_LLM_ALLOWED_ORIGINS", "").split(',') if x.strip()}
    targets = {((p := urlsplit(x)).scheme, p.hostname, p.port or (443 if p.scheme == "https" else 80)) for x in allowed}
    if origin not in targets:
        raise ValueError("LLM destination not approved; configure DASIWA_LLM_ALLOWED_ORIGINS before sending private prompts")


class _ApprovedRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        validate_llm_origin(new_url)
        previous, following = urlsplit(request.full_url), urlsplit(new_url)
        if (previous.scheme, previous.netloc) != (following.scheme, following.netloc):
            raise ValueError("Cross-origin LLM redirect denied")
        return super().redirect_request(request, fp, code, message, headers, new_url)


def open_llm_url(request: Request | str, timeout: float = 10):
    """Validate the initial destination and every followed redirect."""
    validate_llm_origin(request.full_url if isinstance(request, Request) else request)
    return build_opener(ProxyHandler({}), _ApprovedRedirect()).open(request, timeout=timeout)
