import httpx
from a2a.client import ClientConfig, ClientFactory
from a2a.client.client import Client
from a2a.types import AgentCard, Message, SendMessageRequest, Task


ResultType = Task | Message


class A2AClient:
    def __init__(self, timeout: float = 60.0) -> None:
        self._client = httpx.AsyncClient(timeout=timeout)
        self._client_config = ClientConfig(
            streaming=False,
            httpx_client=self._client,
        )
        self._clients_by_url: dict[str, Client] = {}

    async def close(self) -> None:
        await self._client.aclose()

    async def _sdk_client(self, base_url: str) -> Client:
        normalized_url = base_url.rstrip("/")
        client = self._clients_by_url.get(normalized_url)
        if client is not None:
            return client

        client = await ClientFactory.connect(
            normalized_url,
            client_config=self._client_config,
        )
        self._clients_by_url[normalized_url] = client
        return client

    async def get_agent_card(self, base_url: str) -> AgentCard:
        client = await self._sdk_client(base_url)
        return await client.get_card()

    async def send_message(
        self,
        base_url: str,
        request: SendMessageRequest,
    ) -> ResultType:
        client = await self._sdk_client(base_url)

        last_result: ResultType | None = None
        async for event in client.send_message(
            request.params.message,
            configuration=request.params.configuration,
            request_metadata=request.params.metadata,
        ):
            if isinstance(event, tuple):
                task, _update = event
                last_result = task
            else:
                last_result = event

        if last_result is None:
            raise RuntimeError("The A2A request returned no result.")

        return last_result