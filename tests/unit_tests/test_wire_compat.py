"""The requests the existing tools send stay unchanged across releases.

EXPECTED was captured by running _capture_sync() on langchain-octen 0.2.0
(origin/main 20e047e) with octen 0.12.0, the version its poetry.lock pins; this branch
runs the same inputs with octen 0.13.0. A difference means a 0.2.0 tool now sends a
different request, whether from this package or from the octen upgrade.

The octen_search_premier entry was captured the same way on this branch at b3cc8ad,
with octen 0.13.0, before the Extract tool was added. The octen_extract entry was captured
on langchain-octen 0.3.0 (origin/main e63a5f6) with octen 0.13.0.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import pytest
from pydantic import SecretStr

from langchain_octen import (
    OctenBroadSearch,
    OctenBusinessSearch,
    OctenExtract,
    OctenImageSearch,
    OctenNewsSearch,
    OctenPlaceSearch,
    OctenPulseSearch,
    OctenSearchPremier,
    OctenSearchResults,
)
from langchain_octen._utilities import OctenSearchAPIWrapper

KEY = SecretStr("test-api-key-12345")
CANNED = {
    "code": 0,
    "msg": "success",
    "request_id": "rid",
    "data": {"results": [{"title": "T", "url": "https://example.com"}]},
    "meta": {},
}

Call = Tuple[str, str, Dict[str, Any], Any]


def _tools() -> List[Tuple[Any, Dict[str, Any]]]:
    return [
        (
            OctenSearchResults(
                octen_api_key=KEY,
                max_results=3,
                include_domains=["dev.example"],
                include_text=["python"],
                exclude_text=["java"],
                time_basis="published",
                start_time="2025-01-01T00:00:00Z",
                end_time="2025-06-01T00:00:00Z",
                highlight_enabled=True,
                highlight_max_tokens=300,
                format="markdown",
                safesearch="off",
                full_content_enabled=True,
                full_content_max_tokens=1000,
                timeout=9.0,
            ),
            {"query": "q", "exclude_domains": ["b.com"]},
        ),
        (
            OctenBroadSearch(
                octen_api_key=KEY,
                count=2,
                highlight={"enable": True, "max_tokens": 300},
                full_content={"enable": False},
                max_queries=3,
                timeout=9.0,
            ),
            {"query": "q", "include_domains": ["a.com"], "time_range": "week", "language": ["en"]},
        ),
        (
            OctenNewsSearch(octen_api_key=KEY, count=2, subjects={"enable": True, "count": 1}),
            {"query": "q", "exclude_domains": ["b.com"], "time_range": "month"},
        ),
        (
            OctenBusinessSearch(octen_api_key=KEY, entities={"count": 1}),
            {"query": "q", "language": ["en"]},
        ),
        (
            OctenPulseSearch(octen_api_key=KEY, count=1, mode="standard"),
            {"query": "q"},
        ),
        (
            OctenPlaceSearch(octen_api_key=KEY, places={"count": 1}),
            {
                "query": "q",
                "latitude": 35.0,
                "longitude": 139.0,
                "radius": 500,
                "user_location": {"city": "Tokyo"},
            },
        ),
        (
            OctenSearchPremier(
                octen_api_key=KEY,
                count=3,
                result_type="dynamic",
                highlight={"enable": True, "max_tokens": 600},
                full_content={"enable": True, "max_tokens": 1000},
                include_text=["kafka"],
                exclude_text=["ads"],
                language=["en", "de"],
                time_basis="published",
                time_range="year",
                start_time="2025-01-01T00:00:00Z",
                end_time="2025-06-30T23:59:59+08:00",
                format="markdown",
                safesearch="off",
                include_images=True,
                timeout=9.0,
            ),
            {"query": "q", "include_domains": ["a.com"], "exclude_domains": ["b.com"]},
        ),
        (
            OctenExtract(
                octen_api_key=KEY,
                max_urls=3,
                mode="advanced",
                format="text",
                max_age_seconds=600,
                url_timeout=45,
                include_images=True,
                include_videos=True,
                include_audio=True,
                include_links={"scope": "prefer_external", "max_links": 10},
                timeout=100.0,
            ),
            {"urls": ["https://example.com/", "https://docs.octen.ai/"], "query": "q"},
        ),
    ]


# Captured from langchain-octen 0.2.0 (20e047e) with octen 0.12.0; see the module docstring.
EXPECTED: Dict[str, Call] = {
    "octen_search": (
        "POST",
        "/search",
        {
            "count": 3,
            "include_domains": ["dev.example"],
            "exclude_domains": ["b.com"],
            "time_basis": "published",
            "start_time": "2025-01-01T00:00:00Z",
            "end_time": "2025-06-01T00:00:00Z",
            "highlight": {"enable": True, "max_tokens": 300},
            "full_content": {"enable": True, "max_tokens": 1000},
            "include_text": ["python"],
            "exclude_text": ["java"],
            "format": "markdown",
            "safesearch": "off",
            "query": "q",
        },
        9.0,
    ),
    "octen_broad_search": (
        "POST",
        "/broad-search",
        {
            "query": "q",
            "max_queries": 3,
            "search_options": {
                "count": 2,
                "include_domains": ["a.com"],
                "language": ["en"],
                "time_range": "week",
                "highlight": {"enable": True, "max_tokens": 300},
                "full_content": {"enable": False, "max_tokens": 2048},
            },
        },
        9.0,
    ),
    "octen_news_search": (
        "POST",
        "/news-search",
        {
            "count": 2,
            "exclude_domains": ["b.com"],
            "time_range": "month",
            "query": "q",
            "subjects": {"enable": True, "count": 1},
        },
        None,
    ),
    "octen_business_search": (
        "POST",
        "/business-search",
        {"language": ["en"], "query": "q", "entities": {"count": 1}},
        None,
    ),
    "octen_pulse_search": (
        "POST",
        "/pulse-search",
        {"query": "q", "mode": "standard", "count": 1},
        None,
    ),
    "octen_place_search": (
        "POST",
        "/place-search",
        {
            "query": "q",
            "latitude": 35.0,
            "longitude": 139.0,
            "radius": 500,
            "user_location": {"type": "approximate", "city": "Tokyo"},
            "places": {"count": 1},
        },
        None,
    ),
    # Captured at b3cc8ad with octen 0.13.0; see the module docstring.
    "octen_search_premier": (
        "POST",
        "/search-premier",
        {
            "count": 3,
            "include_domains": ["a.com"],
            "exclude_domains": ["b.com"],
            "language": ["en", "de"],
            "time_basis": "published",
            "time_range": "year",
            "start_time": "2025-01-01T00:00:00Z",
            "end_time": "2025-06-30T23:59:59+08:00",
            "highlight": {"enable": True, "max_tokens": 600},
            "full_content": {"enable": True, "max_tokens": 1000},
            "query": "q",
            "result_type": "dynamic",
            "include_text": ["kafka"],
            "exclude_text": ["ads"],
            "format": "markdown",
            "safesearch": "off",
            "include_images": True,
        },
        9.0,
    ),
    # Captured on 0.3.0 (e63a5f6) with octen 0.13.0; see the module docstring.
    "octen_extract": (
        "POST",
        "/extract",
        {
            "urls": ["https://example.com/", "https://docs.octen.ai/"],
            "format": "text",
            "max_age_seconds": 600,
            "query": "q",
            "timeout": 45,
            "include_images": True,
            "include_videos": True,
            "include_audio": True,
            "mode": "advanced",
            "include_links": {"scope": "prefer_external", "max_links": 10},
        },
        100.0,
    ),
}


def _capture_sync() -> Dict[str, Call]:
    calls: Dict[str, Call] = {}
    for tool, args in _tools():
        seen: List[Call] = []

        def fake(
            self: Any,
            method: str,
            endpoint: str,
            timeout: Any = None,
            json: Any = None,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            seen.append((method, endpoint, json, timeout))
            return dict(CANNED)

        with patch("octen.core.http_client.HTTPClient.request", fake):
            tool.invoke(args)
        assert len(seen) == 1, (tool.name, seen)
        calls[tool.name] = seen[0]
    return calls


async def _capture_async() -> Dict[str, Call]:
    calls: Dict[str, Call] = {}
    for tool, args in _tools():
        seen: List[Call] = []

        async def fake(
            self: Any,
            method: str,
            endpoint: str,
            timeout: Any = None,
            json: Any = None,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            seen.append((method, endpoint, json, timeout))
            return dict(CANNED)

        with patch("octen.core.async_http_client.AsyncHTTPClient.request", fake):
            await tool.ainvoke(args)
        assert len(seen) == 1, (tool.name, seen)
        calls[tool.name] = seen[0]
    return calls


def _serialize(calls: Dict[str, Call]) -> str:
    # json.dumps keeps key order, so a reordered body fails too.
    return json.dumps(calls)


def test_existing_tools_send_the_same_requests() -> None:
    assert _serialize(_capture_sync()) == _serialize(EXPECTED)


@pytest.mark.asyncio
async def test_existing_tools_send_the_same_requests_async() -> None:
    assert _serialize(await _capture_async()) == _serialize(EXPECTED)


def _fake_request(seen: List[Call]) -> Any:
    def fake(
        self: Any,
        method: str,
        endpoint: str,
        timeout: Any = None,
        json: Any = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        seen.append((method, endpoint, json, timeout))
        return dict(CANNED)

    return fake


def _post_body(tool: Any, args: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    seen: List[Call] = []
    with patch("octen.core.http_client.HTTPClient.request", _fake_request(seen)):
        tool.invoke(args)
    assert len(seen) == 1, seen
    return seen[0][1], seen[0][2]


async def _post_body_async(tool: Any, args: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    seen: List[Call] = []

    async def fake(self: Any, *a: Any, **kw: Any) -> Dict[str, Any]:
        return _fake_request(seen)(self, *a, **kw)

    with patch("octen.core.async_http_client.AsyncHTTPClient.request", fake):
        await tool.ainvoke(args)
    assert len(seen) == 1, seen
    return seen[0][1], seen[0][2]


# These two have no earlier release to capture from. The expected bodies come from the
# OpenAPI field name and position: `result_type` at the top level of /search, and inside
# `search_options` (not at the top level) of /broad-search.
WEB_RESULT_TYPE_BODY = {"query": "q", "count": 3, "result_type": "dynamic"}
BROAD_RESULT_TYPE_BODY = {
    "query": "q",
    "max_queries": 3,
    "search_options": {"count": 2, "result_type": "dynamic"},
}


def _web_result_type_tool() -> OctenSearchResults:
    return OctenSearchResults(octen_api_key=KEY, max_results=3, result_type="dynamic")


def _broad_result_type_tool() -> OctenBroadSearch:
    return OctenBroadSearch(octen_api_key=KEY, count=2, max_queries=3, result_type="dynamic")


def test_web_search_sends_result_type_at_the_top_level() -> None:
    endpoint, body = _post_body(_web_result_type_tool(), {"query": "q"})

    assert endpoint == "/search"
    assert body == WEB_RESULT_TYPE_BODY


def test_broad_search_sends_result_type_inside_search_options_only() -> None:
    endpoint, body = _post_body(_broad_result_type_tool(), {"query": "q"})

    assert endpoint == "/broad-search"
    assert body == BROAD_RESULT_TYPE_BODY


@pytest.mark.asyncio
async def test_web_search_sends_result_type_at_the_top_level_async() -> None:
    endpoint, body = await _post_body_async(_web_result_type_tool(), {"query": "q"})

    assert endpoint == "/search"
    assert body == WEB_RESULT_TYPE_BODY


@pytest.mark.asyncio
async def test_broad_search_sends_result_type_inside_search_options_only_async() -> None:
    endpoint, body = await _post_body_async(_broad_result_type_tool(), {"query": "q"})

    assert endpoint == "/broad-search"
    assert body == BROAD_RESULT_TYPE_BODY


# user_location: the expected bodies come from the API reference and the SDK's placement
# (top level of /search, /search-premier and /image-search; search_options of /broad-search),
# checked against production on 2026-12-17.
LOCATION = {"city": "San Francisco", "region": "California", "country": "US"}
SENT_LOCATION = {"type": "approximate", **LOCATION}
TOP_LEVEL_TOOLS = {
    "web": (lambda: OctenSearchResults(octen_api_key=KEY, max_results=3), "/search"),
    "premier": (lambda: OctenSearchPremier(octen_api_key=KEY, count=3), "/search-premier"),
    "image": (lambda: OctenImageSearch(octen_api_key=KEY, count=3), "/image-search"),
}


def _broad() -> OctenBroadSearch:
    return OctenBroadSearch(octen_api_key=KEY, count=2, max_queries=3)


def _with_location(base: Dict[str, Any]) -> Dict[str, Any]:
    return {**base, "user_location": SENT_LOCATION}


def _broad_with_location(base: Dict[str, Any]) -> Dict[str, Any]:
    options = {**base.get("search_options", {}), "user_location": SENT_LOCATION}
    return {**base, "search_options": options}


@pytest.mark.parametrize("name", sorted(TOP_LEVEL_TOOLS))
def test_user_location_is_sent_at_the_top_level(name: str) -> None:
    make, path = TOP_LEVEL_TOOLS[name]
    _, base = _post_body(make(), {"query": "q"})
    endpoint, body = _post_body(make(), {"query": "q", "user_location": LOCATION})

    assert endpoint == path
    assert body == _with_location(base)


@pytest.mark.parametrize("name", sorted(TOP_LEVEL_TOOLS))
@pytest.mark.asyncio
async def test_user_location_is_sent_at_the_top_level_async(name: str) -> None:
    make, path = TOP_LEVEL_TOOLS[name]
    _, base = await _post_body_async(make(), {"query": "q"})
    endpoint, body = await _post_body_async(make(), {"query": "q", "user_location": LOCATION})

    assert endpoint == path
    assert body == _with_location(base)


def test_broad_search_sends_user_location_inside_search_options_only() -> None:
    _, base = _post_body(_broad(), {"query": "q"})
    endpoint, body = _post_body(_broad(), {"query": "q", "user_location": LOCATION})

    assert endpoint == "/broad-search"
    assert body == _broad_with_location(base)
    assert "user_location" not in body


@pytest.mark.asyncio
async def test_broad_search_sends_user_location_inside_search_options_only_async() -> None:
    _, base = await _post_body_async(_broad(), {"query": "q"})
    endpoint, body = await _post_body_async(_broad(), {"query": "q", "user_location": LOCATION})

    assert endpoint == "/broad-search"
    assert body == _broad_with_location(base)
    assert "user_location" not in body


def test_image_search_by_url_sends_user_location_at_the_top_level() -> None:
    make, _ = TOP_LEVEL_TOOLS["image"]
    args = {"image_url": "https://example.com/a.png"}
    _, base = _post_body(make(), args)
    _, body = _post_body(make(), {**args, "user_location": LOCATION})

    assert body == _with_location(base)


EMPTY_LOCATIONS = [{}, {"city": ""}, {"city": "  ", "region": None, "timezone": "\t"}]


@pytest.mark.parametrize("name", sorted(TOP_LEVEL_TOOLS))
@pytest.mark.parametrize("location", EMPTY_LOCATIONS)
def test_empty_user_location_is_not_sent(name: str, location: Dict[str, Any]) -> None:
    make, _ = TOP_LEVEL_TOOLS[name]
    _, base = _post_body(make(), {"query": "q"})
    _, body = _post_body(make(), {"query": "q", "user_location": location})

    assert body == base


@pytest.mark.parametrize("location", EMPTY_LOCATIONS)
def test_empty_user_location_is_not_sent_by_broad_search(location: Dict[str, Any]) -> None:
    _, base = _post_body(_broad(), {"query": "q"})
    _, body = _post_body(_broad(), {"query": "q", "user_location": location})

    assert body == base


@pytest.mark.parametrize("name", sorted(TOP_LEVEL_TOOLS))
def test_blank_user_location_fields_are_dropped(name: str) -> None:
    make, _ = TOP_LEVEL_TOOLS[name]
    location = {"city": "  ", "country": "US", "region": " Bavaria "}
    _, body = _post_body(make(), {"query": "q", "user_location": location})

    # Blank fields are dropped; other values are sent as given (R1).
    assert body["user_location"] == {"type": "approximate", "country": "US", "region": " Bavaria "}


def test_user_location_type_from_the_model_is_sent_as_approximate() -> None:
    make, _ = TOP_LEVEL_TOOLS["web"]
    location = {"type": "approximate", "city": "Paris"}
    _, body = _post_body(make(), {"query": "q", "user_location": location})

    assert body["user_location"] == {"type": "approximate", "city": "Paris"}


def test_place_search_no_longer_sends_an_empty_user_location() -> None:
    tool = OctenPlaceSearch(octen_api_key=KEY)
    _, body = _post_body(tool, {"query": "q", "user_location": {"city": ""}})

    assert "user_location" not in body


def _no_request(tool: Any, args: Dict[str, Any]) -> Any:
    seen: List[Call] = []
    with patch("octen.core.http_client.HTTPClient.request", _fake_request(seen)):
        result = tool.invoke(args)
    assert seen == []
    return result


@pytest.mark.parametrize("name", sorted(TOP_LEVEL_TOOLS))
@pytest.mark.parametrize(
    "location", [{"citty": "Paris"}, {"type": "exact"}, "San Francisco"], ids=repr
)
def test_bad_user_location_goes_back_to_the_model(name: str, location: Any) -> None:
    make, _ = TOP_LEVEL_TOOLS[name]

    result = _no_request(make(), {"query": "q", "user_location": location})

    assert isinstance(result, str)
    assert "user_location" in result


def test_bad_user_location_goes_back_to_the_model_from_broad_search() -> None:
    result = _no_request(_broad(), {"query": "q", "user_location": "San Francisco"})

    assert isinstance(result, str)
    assert "user_location" in result


def test_wrapper_does_not_drop_a_non_string_location_field() -> None:
    # Only None and blank strings are left out; anything else goes to the SDK, which rejects it.
    seen: List[Call] = []
    wrapper = OctenSearchAPIWrapper(octen_api_key=KEY)
    with patch("octen.core.http_client.HTTPClient.request", _fake_request(seen)):
        with pytest.raises(Exception):
            wrapper.results("q", user_location={"city": 123, "country": "US"})
    assert seen == []


@pytest.mark.parametrize("location", [False, 0, [], "Paris"])
def test_wrapper_does_not_drop_a_location_that_is_not_an_object(location: Any) -> None:
    seen: List[Call] = []
    wrapper = OctenSearchAPIWrapper(octen_api_key=KEY)
    with patch("octen.core.http_client.HTTPClient.request", _fake_request(seen)):
        with pytest.raises(Exception):
            wrapper.results("q", user_location=location)
    assert seen == []


@pytest.mark.parametrize("location", [{"type": "exact"}, {"type": "exact", "city": "Paris"}])
def test_wrapper_does_not_replace_an_unsupported_location_type(location: Any) -> None:
    seen: List[Call] = []
    wrapper = OctenSearchAPIWrapper(octen_api_key=KEY)
    with patch("octen.core.http_client.HTTPClient.request", _fake_request(seen)):
        with pytest.raises(Exception):
            wrapper.results("q", user_location=location)
    assert seen == []


@pytest.mark.parametrize(
    "location", [{"citty": ""}, {"citty": None}, {"city": "Paris", "citty": " "}]
)
def test_wrapper_leaves_unknown_location_keys_for_the_sdk(location: Any) -> None:
    seen: List[Call] = []
    wrapper = OctenSearchAPIWrapper(octen_api_key=KEY)
    with patch("octen.core.http_client.HTTPClient.request", _fake_request(seen)):
        with pytest.raises(Exception):
            wrapper.results("q", user_location=location)
    assert seen == []
