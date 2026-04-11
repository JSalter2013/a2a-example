from unittest.mock import AsyncMock

import pytest

from src.shared.a2a_client import A2AClient
from src.shared.protocol import build_message_request


@pytest.mark.anyio
async def test_send_message_wraps_transport_errors() -> None:
    client = A2AClient()

    fake_sdk_client = AsyncMock()
    fake_sdk_client.send_message.side_effect = TimeoutError("Client Request timed out")
    client._sdk_client = lambda _base_url: fake_sdk_client  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="A2A client request failed"):
        await client.send_message(
            "http://127.0.0.1:8000",
            build_message_request("test", context_id="ctx-1"),
        )

    await client.close()