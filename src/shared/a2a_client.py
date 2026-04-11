import httpx
from a2a.client import A2AClient as SdkA2AClient
from a2a.types import AgentCard, JSONRPCErrorResponse, Message, SendMessageRequest, Task


ResultType = Task | Message


class A2AClient:
    def __init__(self, timeout: float = 60.0) -> None:
        self._client = httpx.AsyncClient(timeout=timeout)

    async def close(self) -> None:
        await self._client.aclose()

    def _sdk_client(self, base_url: str) -> SdkA2AClient:
        return SdkA2AClient(httpx_client=self._client, url=base_url.rstrip("/"))

    async def get_agent_card(self, base_url: str) -> AgentCard:
        return await self._sdk_client(base_url).get_card()

    async def send_message(
        self,
        base_url: str,
        request: SendMessageRequest,
    ) -> ResultType:
        try:
            response = await self._sdk_client(base_url).send_message(request)
        except Exception as exc:
            raise RuntimeError(f"The A2A client request failed: {exc}") from exc

        if isinstance(response.root, JSONRPCErrorResponse):
            raise RuntimeError(response.root.error.message or "The A2A request failed.")
        return response.root.result