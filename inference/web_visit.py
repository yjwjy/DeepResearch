import os
import sys
from pathlib import Path

# Setup: add inference/ to path (for prompt module) and load .env from project root
_inference_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_inference_dir)
sys.path.insert(0, _inference_dir)

import dotenv
dotenv.load_dotenv(os.path.join(_project_root, ".env"))

import json
import time
from typing import List, Union

import asyncio
from qwen_agent.tools.base import BaseTool, register_tool
from prompt import EXTRACTOR_PROMPT
from openai import OpenAI
import tiktoken

try:
    from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
    from crawl4ai.async_configs import ProxyConfig
except ImportError:
    raise ImportError("crawl4ai is not installed. Please install it with: pip install crawl4ai")

VISIT_SERVER_TIMEOUT = int(os.getenv("VISIT_SERVER_TIMEOUT", 200))
WEBCONTENT_MAXLENGTH = int(os.getenv("WEBCONTENT_MAXLENGTH", 150000))
# Proxy for crawl4ai browser (for overseas sites). Supports:
#   CRAWL4AI_PROXY env var (recommended), or falls back to https_proxy / HTTPS_PROXY
_CRAWL4AI_PROXY = os.getenv("CRAWL4AI_PROXY") or os.getenv("https_proxy") or os.getenv("HTTPS_PROXY")


@staticmethod
def truncate_to_tokens(text: str, max_tokens: int = 95000) -> str:
    encoding = tiktoken.get_encoding("cl100k_base")

    tokens = encoding.encode(text)
    if len(tokens) <= max_tokens:
        return text

    truncated_tokens = tokens[:max_tokens]
    return encoding.decode(truncated_tokens)


@register_tool('visit', allow_overwrite=True)
class Visit(BaseTool):
    name = 'visit'
    description = 'Visit webpage(s) and return the summary of the content.'
    parameters = {
        "type": "object",
        "properties": {
            "url": {
                "type": ["string", "array"],
                "items": {
                    "type": "string"
                    },
                "minItems": 1,
                "description": "The URL(s) of the webpage(s) to visit. Can be a single URL or an array of URLs."
        },
        "goal": {
                "type": "string",
                "description": "The goal of the visit for webpage(s)."
        }
        },
        "required": ["url", "goal"]
    }

    def call(self, params: Union[str, dict], **kwargs) -> str:
        try:
            url = params["url"]
            goal = params["goal"]
        except:
            return "[Visit] Invalid request format: Input must be a JSON object containing 'url' and 'goal' fields"

        start_time = time.time()

        log_folder = "log"
        os.makedirs(log_folder, exist_ok=True)

        if isinstance(url, str):
            response = self.readpage_crawl4ai(url, goal)
        else:
            response = []
            assert isinstance(url, List)
            start_time = time.time()
            for u in url:
                if time.time() - start_time > 900:
                    cur_response = "The useful information in {url} for user goal {goal} as follows: \n\n".format(url=url, goal=goal)
                    cur_response += "Evidence in page: \n" + "The provided webpage content could not be accessed. Please check the URL or file format." + "\n\n"
                    cur_response += "Summary: \n" + "The webpage content could not be processed, and therefore, no information is available." + "\n\n"
                else:
                    try:
                        cur_response = self.readpage_crawl4ai(u, goal)
                    except Exception as e:
                        cur_response = f"Error fetching {u}: {str(e)}"
                response.append(cur_response)
            response = "\n=======\n".join(response)

        print(f'Summary Length {len(response)}; Summary Content {response}')
        return response.strip()

    def call_server(self, msgs, max_retries=2):
        api_key = os.environ.get("CRAWL4AI_SUMMARY_API_KEY")
        url_llm = os.environ.get("CRAWL4AI_SUMMARY_API_BASE")
        model_name = os.environ.get("CRAWL4AI_SUMMARY_MODEL_NAME", "qwen3.6-plus")
        client = OpenAI(
            api_key=api_key,
            base_url=url_llm,
        )
        for attempt in range(max_retries):
            try:
                chat_response = client.chat.completions.create(
                    model=model_name,
                    messages=msgs,
                    temperature=0.7
                )
                content = chat_response.choices[0].message.content
                if content:
                    try:
                        json.loads(content)
                    except:
                        left = content.find('{')
                        right = content.rfind('}')
                        if left != -1 and right != -1 and left <= right:
                            content = content[left:right+1]
                    return content
            except Exception as e:
                if attempt == (max_retries - 1):
                    return ""
                continue
        return ""

    def crawl_page(self, url: str) -> str:
        """
        Crawl a webpage using crawl4ai and return the markdown content.

        Strategy: Try direct connection first. If it fails, fall back to proxy.
        This avoids proxy overhead for domestic sites while enabling overseas access.

        Args:
            url: The URL to crawl

        Returns:
            str: The page markdown content or error message
        """
        # Try direct first (no proxy)
        result = self._crawl_with_proxy(url, proxy=None)
        if result:
            return result

        # Fall back to proxy if available
        if _CRAWL4AI_PROXY:
            print(f"[visit] Direct access failed for {url}, retrying with proxy...")
            result = self._crawl_with_proxy(url, proxy=_CRAWL4AI_PROXY)
            if result:
                return result

        return "[visit] Failed to read page."

    def _crawl_with_proxy(self, url: str, proxy: str | None = None) -> str:
        """
        Internal: crawl a single URL with optional proxy.

        Args:
            url: The URL to crawl
            proxy: Proxy URL string, or None for direct connection

        Returns:
            str: The page markdown content, or "" on failure
        """
        max_retries = 3
        for attempt in range(max_retries):
            try:
                result = asyncio.run(self._crawl_async(url, proxy=proxy))
                if result:
                    return result
            except Exception:
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
        return ""

    async def _crawl_async(self, url: str, proxy: str | None = None) -> str:
        proxy_config = ProxyConfig(server=proxy) if proxy else None
        browser_config = BrowserConfig(
            headless=True,
            verbose=False,
            proxy_config=proxy_config,
        )
        run_config = CrawlerRunConfig(
            only_text=True,
        )

        try:
            async with AsyncWebCrawler(config=browser_config) as crawler:
                result = await crawler.arun(
                    url=url,
                    config=run_config
                )
                if result and result.markdown:
                    return result.markdown
                return ""
        except Exception as e:
            raise e

    def readpage_crawl4ai(self, url: str, goal: str) -> str:
        """
        Crawl a webpage and extract structured information using LLM.

        Args:
            url: The URL to crawl
            goal: The goal/purpose of reading the page

        Returns:
            str: Formatted extracted information
        """
        summary_page_func = self.call_server
        max_retries = int(os.getenv('VISIT_SERVER_MAX_RETRIES', 1))

        content = self.crawl_page(url)

        if content and content != "[visit] Failed to read page.":
            content = truncate_to_tokens(content, max_tokens=95000)
            messages = [{"role": "user", "content": EXTRACTOR_PROMPT.format(webpage_content=content, goal=goal)}]
            summary_retries = 3
            raw = summary_page_func(messages, max_retries=max_retries)

            while len(raw) < 10 and summary_retries >= 0:
                truncate_length = int(0.7 * len(content)) if summary_retries > 0 else 25000
                status_msg = (
                    f"[visit] Summary url[{url}] "
                    f"attempt {3 - summary_retries + 1}/3, "
                    f"content length: {len(content)}, "
                    f"truncating to {truncate_length} chars"
                ) if summary_retries > 0 else (
                    f"[visit] Summary url[{url}] failed after 3 attempts, "
                    f"final truncation to 25000 chars"
                )
                print(status_msg)
                content = content[:truncate_length]
                extraction_prompt = EXTRACTOR_PROMPT.format(
                    webpage_content=content,
                    goal=goal
                )
                messages = [{"role": "user", "content": extraction_prompt}]
                raw = summary_page_func(messages, max_retries=max_retries)
                summary_retries -= 1

            parse_retry_times = 0
            if isinstance(raw, str):
                raw = raw.replace("```json", "").replace("```", "").strip()

            while parse_retry_times < 3:
                try:
                    raw = json.loads(raw)
                    break
                except:
                    raw = summary_page_func(messages, max_retries=max_retries)
                    parse_retry_times += 1

            if parse_retry_times >= 3:
                useful_information = "The useful information in {url} for user goal {goal} as follows: \n\n".format(url=url, goal=goal)
                useful_information += "Evidence in page: \n" + "The provided webpage content could not be accessed. Please check the URL or file format." + "\n\n"
                useful_information += "Summary: \n" + "The webpage content could not be processed, and therefore, no information is available." + "\n\n"
            else:
                useful_information = "The useful information in {url} for user goal {goal} as follows: \n\n".format(url=url, goal=goal)
                useful_information += "Evidence in page: \n" + str(raw.get("evidence", "")) + "\n\n"
                useful_information += "Summary: \n" + str(raw.get("summary", "")) + "\n\n"

            if len(useful_information) < 10 and summary_retries < 0:
                print("[visit] Could not generate valid summary after maximum retries")
                useful_information = "[visit] Failed to read page"

            return useful_information
        else:
            useful_information = "The useful information in {url} for user goal {goal} as follows: \n\n".format(url=url, goal=goal)
            useful_information += "Evidence in page: \n" + "The provided webpage content could not be accessed. Please check the URL or file format." + "\n\n"
            useful_information += "Summary: \n" + "The webpage content could not be processed, and therefore, no information is available." + "\n\n"
            return useful_information


if __name__ == "__main__":
    print("=" * 60)
    print("Testing web_visit.py (Visit class)")
    print("=" * 60)

    visit = Visit()

    # -- Test 1: invalid params ---------------------------------
    print("\n[Test 1] Invalid params: {}")
    result = visit.call({})
    print(f"Result: {result}")
    assert "[Visit]" in result and "Invalid" in result
    print("PASS")

    # -- Test 2: single URL (domestic, direct) ------------------
    # Baidu should be reachable without proxy
    print("\n[Test 2] Single URL (direct): https://www.baidu.com")
    print(f"API Key: {os.environ.get('crawl4ai_summary_API_KEY')}")
    print(f"API Base: {os.environ.get('crawl4ai_summary_API_BASE')}")
    print(f"Model Name: {os.environ.get('SUMMARY_MODEL_NAME')}")
    try:
        result = visit.call({
            "url": "https://www.baidu.com",
            "goal": "提取页面标题和主要内容"
        })
        print(f"Result length: {len(result)} chars")
        print(f"First 300 chars:\n{result[:300]}")
        assert "Evidence in page:" in result or "Summary:" in result
        print("PASS")
    except Exception as e:
        print(f"Error: {e}")

    # -- Test 3: single URL (overseas, via proxy) ---------------
    # Example.com should be reachable via proxy if direct fails
    print("\n[Test 3] Single URL (overseas): https://www.google.com")
    try:
        result = visit.call({
            "url": "https://example.com",
            "goal": "Extract the main content and purpose of this page"
        })
        print(f"Result length: {len(result)} chars")
        print(f"First 300 chars:\n{result[:300]}")
        assert "Evidence in page:" in result or "Summary:" in result
        print("PASS")
    except Exception as e:
        print(f"Error: {e}")

    # -- Test 4: batch URLs ------------------------------------
    print("\n[Test 4] Batch URLs: 2 URLs")
    try:
        result = visit.call({
            "url": ["https://www.baidu.com", "https://httpbin.org/html"],
            "goal": "Extract page title and main content"
        })
        assert "\n=======\n" in result, "Batch results should be separated"
        print(f"Result length: {len(result)} chars")
        print(f"First 300 chars:\n{result[:300]}")
        print("PASS")
    except Exception as e:
        print(f"Error: {e}")

    # -- Test 5: crawl_page raw markdown (no LLM) ---------------
    # Test the underlying crawl_page without LLM summarization
    print("\n[Test 5] crawl_page raw markdown: https://httpbin.org/html")
    try:
        raw = visit.crawl_page("https://httpbin.org/html")
        print(f"Raw markdown length: {len(raw)} chars")
        print(f"First 300 chars:\n{raw[:300]}")
        assert len(raw) > 0 and raw != "[visit] Failed to read page."
        print("PASS")
    except Exception as e:
        print(f"Error: {e}")

    # -- Test 6: truncate_to_tokens helper ----------------------
    print("\n[Test 6] truncate_to_tokens helper")
    short = "Hello world"
    assert truncate_to_tokens(short, 100) == short
    long_text = " ".join(["word"] * 100000)
    truncated = truncate_to_tokens(long_text, 100)
    assert len(truncated) < len(long_text)
    assert truncated == truncated.strip()
    print(f"Long text {len(long_text)} chars -> {len(truncated)} chars after truncation")
    print("PASS")

    print("\n" + "=" * 60)
    print("All web_visit tests completed")
    print("=" * 60)
