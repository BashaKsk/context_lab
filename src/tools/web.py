"""Web search through Tavily. Only result text is used: no page is opened."""

from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx
from pydantic import SecretStr


class SearchError(Exception):
    """The message is safe to show and never contains the key."""


@dataclass(frozen=True)
class WebResult:
    title: str
    url: str
    text: str
    date: str | None = None

    @property
    def domain(self) -> str:
        return (urlsplit(self.url).hostname or "").removeprefix("www.")


class TavilySearch:
    def __init__(self, key: SecretStr) -> None:
        self._key = key

    def search(self, query: str, limit: int = 5) -> list[WebResult]:
        try:
            response = httpx.post(
                "https://api.tavily.com/search",
                headers={"Authorization": f"Bearer {self._key.get_secret_value()}"},
                json={"query": query[:400], "max_results": limit},
                timeout=30,
            )
        except httpx.HTTPError as error:
            raise SearchError(f"The search service could not be reached ({type(error).__name__}).") from None
        if response.status_code in (401, 403):
            raise SearchError("The search service rejected the key. Check TAVILY_API_KEY in the .env file.")
        if response.status_code != 200:
            raise SearchError(f"The search service answered with error {response.status_code}.")
        results = [
            WebResult(
                title=str(item.get("title") or "Untitled"),
                url=str(item["url"]),
                text=str(item.get("content") or ""),
                date=item.get("published_date"),
            )
            for item in response.json().get("results", [])
            if str(item.get("url", "")).startswith(("https://", "http://"))
        ]
        unique = {result.url: result for result in results if result.text}
        return list(unique.values())
