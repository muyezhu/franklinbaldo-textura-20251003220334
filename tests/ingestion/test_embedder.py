import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest

from textura.ingestion.embedder import (
    LocalEmbedder,
    RemoteEmbedder,
    get_embedder,
)

# Sample data for testing
SAMPLE_CHUNKS = ["Hello world", "This is a test"]
SAMPLE_EMBEDDING_1 = np.array([0.1, 0.2, 0.3])
SAMPLE_EMBEDDING_2 = np.array([0.4, 0.5, 0.6])
SAMPLE_API_RESPONSE = {
    "data": [
        {"embedding": SAMPLE_EMBEDDING_1.tolist()},
        {"embedding": SAMPLE_EMBEDDING_2.tolist()},
    ]
}


@pytest.fixture
def mock_httpx_client():
    """Fixture to mock httpx.AsyncClient."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = SAMPLE_API_RESPONSE

    async def mock_post(*args, **kwargs):
        return mock_response

    mock_async_client = MagicMock(spec=httpx.AsyncClient)
    mock_async_client.__aenter__.return_value.post = AsyncMock(
        side_effect=mock_post
    )

    with patch("httpx.AsyncClient", return_value=mock_async_client) as mock_client:
        yield mock_client


@pytest.fixture
def remote_embedder():
    """Fixture to create a RemoteEmbedder instance with a dummy API key."""
    return RemoteEmbedder(api_key="test_api_key")


@pytest.mark.asyncio
async def test_remote_embedder_success(remote_embedder, mock_httpx_client):
    """Test successful embedding generation with RemoteEmbedder."""
    embeddings = await remote_embedder.agenerate_embeddings(SAMPLE_CHUNKS)

    assert len(embeddings) == 2
    np.testing.assert_array_equal(embeddings[0], SAMPLE_EMBEDDING_1)
    np.testing.assert_array_equal(embeddings[1], SAMPLE_EMBEDDING_2)

    # Verify that the async client was called correctly
    post_mock = mock_httpx_client.return_value.__aenter__.return_value.post
    post_mock.assert_called_once()
    _, kwargs = post_mock.call_args
    assert kwargs["json"]["input"] == SAMPLE_CHUNKS


def test_remote_embedder_no_api_key():
    """Test that RemoteEmbedder returns an empty list if no API key is provided."""
    embedder = RemoteEmbedder(api_key="")
    embeddings = embedder.generate_embeddings(SAMPLE_CHUNKS)
    assert embeddings == []


@pytest.mark.asyncio
async def test_remote_embedder_http_status_error(remote_embedder):
    """Test RemoteEmbedder handling of HTTP status errors (e.g., 401, 500)."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 500
    mock_response.text = "Internal Server Error"
    mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "Server Error", request=MagicMock(), response=mock_response
    )

    mock_async_client = MagicMock(spec=httpx.AsyncClient)
    mock_async_client.__aenter__.return_value.post = AsyncMock(
        return_value=mock_response
    )

    with patch("httpx.AsyncClient", return_value=mock_async_client):
        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            embeddings = await remote_embedder.agenerate_embeddings(SAMPLE_CHUNKS)
            assert embeddings == []
            # Verify retries happened for server error
            assert mock_sleep.call_count == remote_embedder.max_retries - 1


@pytest.mark.asyncio
async def test_remote_embedder_request_error_with_retries(remote_embedder):
    """Test RemoteEmbedder retry mechanism on httpx.RequestError."""
    mock_async_client = MagicMock(spec=httpx.AsyncClient)
    mock_async_client.__aenter__.return_value.post = AsyncMock(
        side_effect=httpx.RequestError("Connection failed")
    )

    with patch("httpx.AsyncClient", return_value=mock_async_client):
        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            embeddings = await remote_embedder.agenerate_embeddings(SAMPLE_CHUNKS)
            assert embeddings == []
            post_mock = mock_async_client.__aenter__.return_value.post
            assert post_mock.call_count == remote_embedder.max_retries
            assert mock_sleep.call_count == remote_embedder.max_retries - 1


# --- Tests for get_embedder factory ---


@patch.dict(
    "os.environ", {"EMBEDDING_BACKEND": "remote", "OPENAI_API_KEY": "fake_key"}
)
def test_get_embedder_remote():
    """Test factory function for remote embedder."""
    embedder = get_embedder()
    assert isinstance(embedder, RemoteEmbedder)
    assert embedder.api_key == "fake_key"


@patch.dict("os.environ", {"EMBEDDING_BACKEND": "remote"}, clear=True)
def test_get_embedder_remote_no_key_raises_error():
    """Test factory raises ValueError if remote is selected but no key is set."""
    with pytest.raises(ValueError):
        get_embedder()


@patch("textura.ingestion.embedder.SENTENCE_TRANSFORMER_AVAILABLE", True)
@patch("textura.ingestion.embedder.SentenceTransformer")
def test_get_embedder_local_available(mock_st_class):
    """Test factory function for local embedder when library is available."""
    mock_st_class.return_value = MagicMock()
    embedder = get_embedder(backend="local")
    assert isinstance(embedder, LocalEmbedder)


@patch("textura.ingestion.embedder.SENTENCE_TRANSFORMER_AVAILABLE", False)
@patch.dict("os.environ", {"OPENAI_API_KEY": "fake_key_for_fallback"})
def test_get_embedder_local_fallback_to_remote():
    """Test factory falls back to remote when local is unavailable but remote is configured."""
    embedder = get_embedder(backend="local")
    assert isinstance(embedder, RemoteEmbedder)
    assert embedder.api_key == "fake_key_for_fallback"


@patch("textura.ingestion.embedder.SENTENCE_TRANSFORMER_AVAILABLE", False)
@patch.dict("os.environ", {}, clear=True)
def test_get_embedder_local_unavailable_no_fallback_raises_error():
    """Test factory raises ImportError if local is unavailable and no fallback is possible."""
    with pytest.raises(ImportError):
        get_embedder(backend="local")


def test_get_embedder_unknown_backend_raises_error():
    """Test factory raises ValueError for an unknown backend type."""
    with pytest.raises(ValueError):
        get_embedder(backend="unknown_backend")