"""Tests for ServiceClient create_training_client_from_state method."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pytest
from respx import MockRouter

import tcrl
from tcrl import types

BASE_URL = os.environ.get("TEST_API_BASE_URL", "http://127.0.0.1:4010")
TCRL_PATH = "tcrl://test-model-123/weights/checkpoint-001"


def _mock_session_bootstrap(respx_mock: MockRouter) -> None:
    """Mock the requests issued while `ServiceClient` bootstraps its session."""
    respx_mock.post("/api/v1/create_session").mock(
        return_value=httpx.Response(200, json={"session_id": "test-session"})
    )
    respx_mock.post("/api/v1/session_heartbeat").mock(
        return_value=httpx.Response(200, json={"type": "session_heartbeat"})
    )


@pytest.fixture
def service_client(respx_mock: MockRouter) -> tcrl.ServiceClient:
    # Session bootstrap routes are not the subject of these tests, so they are
    # not asserted for being called.
    respx_mock.assert_all_called = False
    _mock_session_bootstrap(respx_mock)
    return tcrl.ServiceClient(base_url=BASE_URL)


@pytest.fixture
def weights_info() -> types.WeightsInfoResponse:
    return types.WeightsInfoResponse(
        base_model="meta-llama/Llama-3.2-1B", is_lora=True, lora_rank=32
    )


def mock_state_endpoints(respx_mock: MockRouter, weights_info: types.WeightsInfoResponse) -> Any:
    """Mock the endpoints used when creating a training client from a checkpoint."""
    info_route = respx_mock.post("/api/v1/weights_info").mock(
        return_value=httpx.Response(200, json=weights_info.model_dump())
    )
    respx_mock.post("/api/v1/models").mock(
        return_value=httpx.Response(200, json={"model_id": "new-model-id"})
    )
    respx_mock.post("/api/v1/load_weights").mock(return_value=httpx.Response(200, json={}))
    return info_route


@pytest.mark.respx(base_url=BASE_URL)
async def test_create_training_client_from_state_async(
    respx_mock: MockRouter,
    weights_info: types.WeightsInfoResponse,
    service_client: tcrl.ServiceClient,
) -> None:
    """Test create_training_client_from_state_async uses public endpoint."""
    mock_state_endpoints(respx_mock, weights_info)

    training_client = await service_client.create_training_client_from_state_async(TCRL_PATH)

    assert training_client is not None
    assert training_client.model_id == "new-model-id"


@pytest.mark.respx(base_url=BASE_URL)
async def test_create_training_client_from_state_async_with_user_metadata(
    respx_mock: MockRouter,
    weights_info: types.WeightsInfoResponse,
    service_client: tcrl.ServiceClient,
) -> None:
    """Test create_training_client_from_state_async preserves user metadata."""
    mock_state_endpoints(respx_mock, weights_info)

    training_client = await service_client.create_training_client_from_state_async(
        TCRL_PATH, user_metadata={"key1": "value1", "key2": "value2"}
    )

    assert training_client is not None


@pytest.mark.respx(base_url=BASE_URL)
async def test_create_training_client_from_state_async_not_lora(
    respx_mock: MockRouter,
    service_client: tcrl.ServiceClient,
) -> None:
    """Test create_training_client_from_state_async raises assertion for non-LoRA model."""
    non_lora_info = types.WeightsInfoResponse(
        base_model="meta-llama/Llama-3.2-1B", is_lora=False, lora_rank=None
    )
    respx_mock.post("/api/v1/weights_info").mock(
        return_value=httpx.Response(200, json=non_lora_info.model_dump())
    )

    # Should raise AssertionError because is_lora=False or lora_rank=None
    with pytest.raises(AssertionError):
        await service_client.create_training_client_from_state_async(TCRL_PATH)


@pytest.mark.respx(base_url=BASE_URL)
async def test_create_training_client_from_state_async_uses_public_endpoint(
    respx_mock: MockRouter,
    weights_info: types.WeightsInfoResponse,
    service_client: tcrl.ServiceClient,
) -> None:
    """Test that create_training_client_from_state_async uses get_weights_info_by_tcrl_path."""
    info_route = mock_state_endpoints(respx_mock, weights_info)

    await service_client.create_training_client_from_state_async(TCRL_PATH)

    # Verify it uses the public endpoint (weights_info), not the full training run endpoint.
    assert info_route.called


@pytest.mark.respx(base_url=BASE_URL)
def test_create_training_client_from_state_sync(
    respx_mock: MockRouter,
    weights_info: types.WeightsInfoResponse,
    service_client: tcrl.ServiceClient,
) -> None:
    """Test create_training_client_from_state (sync) uses public endpoint."""
    mock_state_endpoints(respx_mock, weights_info)

    training_client = service_client.create_training_client_from_state(TCRL_PATH)

    assert training_client is not None
    assert training_client.model_id == "new-model-id"


@pytest.mark.respx(base_url=BASE_URL)
def test_create_training_client_from_state_sync_uses_public_endpoint(
    respx_mock: MockRouter,
    weights_info: types.WeightsInfoResponse,
    service_client: tcrl.ServiceClient,
) -> None:
    """Test that create_training_client_from_state (sync) uses get_weights_info_by_tcrl_path."""
    info_route = mock_state_endpoints(respx_mock, weights_info)

    service_client.create_training_client_from_state(TCRL_PATH)

    # Verify it uses the public endpoint (weights_info), not the full training run endpoint.
    assert info_route.called
