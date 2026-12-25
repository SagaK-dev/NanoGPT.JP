import unittest
from unittest.mock import AsyncMock

from nanochat.vllm_client import VLLMClient, VLLMError


class Response:
    status = 400

    def __init__(self, body):
        self.body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def text(self):
        return self.body


class Session:
    def __init__(self, body):
        self.body = body

    def request(self, *args, **kwargs):
        return Response(self.body)


class RedactionTests(unittest.IsolatedAsyncioTestCase):
    async def test_truncation_never_exposes_key_prefix(self):
        key = "synthetic-secret-key"
        client = VLLMClient("http://example.test", "model", api_key=key, retry_limit=0)
        client._session = Session("x" * 990 + key)
        with self.assertRaises(VLLMError) as caught:
            await client._request_json("GET", "/v1/models")
        self.assertNotIn("synthetic-", str(caught.exception))
        self.assertIn("<redacted>", str(caught.exception))

    async def test_model_list_error_redacts_key(self):
        key = "synthetic-secret-key"
        client = VLLMClient("http://example.test", "model", api_key=key, retry_limit=0)
        client._request_json = AsyncMock(return_value={"data": [{"id": key}]})
        with self.assertRaises(VLLMError) as caught:
            await client.validate_model()
        self.assertNotIn(key, str(caught.exception))
        self.assertIn("<redacted>", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
