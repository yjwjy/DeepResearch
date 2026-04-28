import os
import sys
from pathlib import Path

# Setup: add inference/ to path and load .env from project root
_inference_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_inference_dir)
sys.path.insert(0, _inference_dir)

import dotenv
dotenv.load_dotenv(os.path.join(_project_root, ".env"))

import time
from typing import Any, List, Union, Optional

import requests

from qwen_agent.tools.base import BaseTool, register_tool


AI_HUB_SEARCH_BASE_URL = os.getenv("AI_HUB_SEARCH_BASE_URL")
AI_HUB_SEARCH_TOKEN = os.getenv("AI_HUB_SEARCH_TOKEN")
MAX_RETRIES = int(os.getenv("WEB_SEARCH_MAX_RETRIES", 3))
RETRY_DELAY = float(os.getenv("WEB_SEARCH_RETRY_DELAY", 1.0))
TIMEOUT = int(os.getenv("WEB_SEARCH_TIMEOUT", 60))


@register_tool("search", allow_overwrite=True)
class Search(BaseTool):
    name = "search"
    description = "Performs batched web searches: supply an array 'query'; the tool retrieves the top 10 results for each query in one call."
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "array",
                "items": {
                    "type": "string"
                },
                "description": "Array of query strings. Include multiple complementary search queries in a single call."
            },
        },
        "required": ["query"],
    }

    def __init__(self, cfg: Optional[dict] = None):
        super().__init__(cfg)

    def call(self, params: Union[str, dict], **kwargs) -> str:
        try:
            query = params["query"]
        except:
            return "[Search] Invalid request format: Input must be a JSON object containing 'query' field"

        if isinstance(query, str):
            response = self.search_with_ai_hub(query)
        else:
            assert isinstance(query, List)
            responses = []
            for q in query:
                responses.append(self.search_with_ai_hub(q))
            response = "\n=======\n".join(responses)

        return response

    def search_with_ai_hub(self, query: str) -> str:
        if not AI_HUB_SEARCH_BASE_URL or not AI_HUB_SEARCH_TOKEN:
            raise ValueError(
                "AI_HUB_SEARCH_BASE_URL or AI_HUB_SEARCH_TOKEN is not set! "
                "Please set them as environment variables."
            )

        url = f"{AI_HUB_SEARCH_BASE_URL}/customsearch/google/search"
        headers = {
            "Authorization": f"Bearer {AI_HUB_SEARCH_TOKEN}",
            "Content-Type": "application/json",
        }
        body = {"q": query}

        for i in range(MAX_RETRIES):
            try:
                response = requests.post(url, headers=headers, json=body, timeout=TIMEOUT)
                response.raise_for_status()
                results = response.json()

                organic_results = []
                if "organic" in results:
                    organic_results = results["organic"]
                else:
                    for value in results.values():
                        if isinstance(value, list) and len(value) > 0:
                            organic_results = value
                            break

                return self._format_results(query, organic_results)
            except Exception as e:
                if i < MAX_RETRIES - 1:
                    print(f"Error occurred during web search: {e}, retry {i + 1}/{MAX_RETRIES}", file=sys.stderr)
                    time.sleep(RETRY_DELAY)
                else:
                    raise ValueError(f"Error occurred during web search: {e}")

    @staticmethod
    def _format_results(query: str, search_results: List[Any]) -> str:
        web_snippets = []
        idx = 0
        for doc in search_results:
            idx += 1
            date_published = ""
            if "date" in doc:
                date_published = "\nDate published: " + doc["date"]

            source = ""
            if "source" in doc:
                source = "\nSource: " + doc["source"]

            snippet = ""
            if "snippet" in doc:
                snippet = "\n" + doc["snippet"]

            redacted_version = f"{idx}. [{doc.get('title', '')}]({doc.get('link', '')}){date_published}{source}\n{snippet}"
            redacted_version = redacted_version.replace("Your browser can't play this video.", "")
            web_snippets.append(redacted_version)

        if not web_snippets:
            return f"No results found for '{query}'. Try with a more general query."

        content = f"A Google search for '{query}' found {len(web_snippets)} results:\n\n## Web Results\n" + "\n\n".join(web_snippets)
        return content


if __name__ == "__main__":
    import json

    print("=" * 60)
    print("Testing web_search.py (Search class)")
    print("=" * 60)

    search = Search()

    # Test 1: single string query
    print("\n[Test 1] Single string query: '今日A股行情'")
    try:
        result = search.call({"query": "今日A股行情"})
        print(f"Result length: {len(result)} chars")
        print(f"First 500 chars:\n{result[:500]}")
    except Exception as e:
        print(f"Error: {e}")

    # Test 2: batch array query
    print("\n[Test 2] Array query: ['比特币价格', '黄金走势']")
    try:
        result = search.call({"query": ["比特币价格", "黄金走势"]})
        print(f"Result length: {len(result)} chars")
        print(f"First 500 chars:\n{result[:500]}")
    except Exception as e:
        print(f"Error: {e}")

    # Test 3: invalid params
    print("\n[Test 3] Invalid params: {}")
    result = search.call({})
    print(f"Result: {result}")
    assert "[Search]" in result and "Invalid" in result
    print("PASS")

    print("\n" + "=" * 60)
    print("All web_search tests completed")
    print("=" * 60)
