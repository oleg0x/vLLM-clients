import aiohttp
import asyncio
import requests
from typing import List, Dict



class SyncVllmClient:

    def __init__(self, model: str, base_url: str, system_prompt: str, **generation_params):
        self.model = model
        self.base_url = f"{base_url.rstrip('/')}/v1/chat/completions"
        self.system_prompt = system_prompt
        self.payload = {
            "model": self.model,
            "stream": False,
            **generation_params
        }
        print("SyncVllmClient has been initialized.")


    def chat_completion(self, request, examples=None):
        messages = [{"role": "system", "content": self.system_prompt}]
        if examples:
            for (q, a) in examples:
                messages.append({"role": "user", "content": q})
                messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": request})

        payload = self.payload.copy()
        payload["messages"] = messages

        response = requests.post(self.base_url, json=payload)
        response.raise_for_status()
        return response.json()



class AsyncVllmClient:

    def __init__(self, model: str, base_url: str, system_prompt: str, **generation_params):
        self.model = model
        self.base_url = f"{base_url.rstrip('/')}/v1/chat/completions"
        self.system_prompt = system_prompt
        self.payload = {
            "model": self.model,
            "stream": False,
            **generation_params
        }
        self.concurrency_limit = 50
        print("AsyncVllmClient has been initialized.")


    async def _send_request(self, session: aiohttp.ClientSession, messages: List[Dict[str, str]]) -> Dict:
        full_messages = [{"role": "system", "content": self.system_prompt}] + messages
        payload = self.payload.copy()
        payload["messages"] = full_messages

        for attempt in range(3):
            try:
                timeout = aiohttp.ClientTimeout(total=30)
                async with session.post(self.base_url, json=payload, timeout=timeout) as response:
                    response.raise_for_status()
                    result = await response.json()
                    return result
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                print(f"Request attempt {attempt + 1} failed: {str(e)}")
                if attempt == 2:  # Last attempt
                    return {"error": str(e), "status": "failed"}
                await asyncio.sleep(2**attempt)
            except Exception as e:
                print(f"Unexpected error: {str(e)}")
                return {"error": str(e), "status": "failed"}


    async def generate_batch(self, requests: List[str]) -> List[Dict]:
        """Process multiple requests concurrently."""
        if not requests:
            return []

        prompts = [[{"role": "user", "content": req}] for req in requests]

        connector = aiohttp.TCPConnector(
            limit=self.concurrency_limit,
            limit_per_host=self.concurrency_limit
        )

        async with aiohttp.ClientSession(connector=connector) as session:
            #tasks = [sem_task(chat, session) for chat in prompts]
            tasks = [self._send_request(session, chat) for chat in prompts]
            results = await asyncio.gather(*tasks, return_exceptions=False)
            return results
