import asyncio
import os
from abc import ABC, abstractmethod

import httpx
import numpy as np
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

try:
    from sentence_transformers import SentenceTransformer

    SENTENCE_TRANSFORMER_AVAILABLE = True
except ImportError:
    SentenceTransformer = None
    SENTENCE_TRANSFORMER_AVAILABLE = False


class Embedder(ABC):
    """Abstract base class for embedding generators."""

    @abstractmethod
    def generate_embeddings(self, text_chunks: list[str]) -> list[np.ndarray]:
        """
        Synchronously generates embeddings for a list of text chunks.

        Args:
            text_chunks: A list of strings.

        Returns:
            A list of numpy arrays, where each array is the embedding for a chunk.
        """
        pass

    @abstractmethod
    async def agenerate_embeddings(self, text_chunks: list[str]) -> list[np.ndarray]:
        """
        Asynchronously generates embeddings for a list of text chunks.

        Args:
            text_chunks: A list of strings.

        Returns:
            A list of numpy arrays, where each array is the embedding for a chunk.
        """
        pass


class LocalEmbedder(Embedder):
    """
    Generates text embeddings using local SentenceTransformer models.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        if not SENTENCE_TRANSFORMER_AVAILABLE:
            raise ImportError(
                "sentence_transformers library is not installed. "
                "Please install it with `pip install sentence-transformers` to use LocalEmbedder."
            )
        try:
            self.model = SentenceTransformer(model_name)
        except Exception as e:
            print(f"Error initializing SentenceTransformer model '{model_name}': {e}")
            self.model = None

    def generate_embeddings(self, text_chunks: list[str]) -> list[np.ndarray]:
        if not self.model:
            print("Error: SentenceTransformer model not available.")
            return []
        if not text_chunks:
            return []
        try:
            embeddings = self.model.encode(
                text_chunks, convert_to_numpy=True, show_progress_bar=False
            )
            return [emb for emb in embeddings]
        except Exception as e:
            print(f"Error generating local embeddings: {e}")
            return []

    async def agenerate_embeddings(self, text_chunks: list[str]) -> list[np.ndarray]:
        # Local embedder is synchronous, so we just call the sync method
        return self.generate_embeddings(text_chunks)


class RemoteEmbedder(Embedder):
    """
    Generates text embeddings using a remote API (e.g., OpenAI, Gemini).
    """

    def __init__(
        self,
        api_key: str,
        model_name: str = "text-embedding-ada-002",
        api_url: str = "https://api.openai.com/v1/embeddings",
    ):
        self.api_key = api_key
        self.model_name = model_name
        self.api_url = api_url
        self.timeout = 10.0
        self.max_retries = 3

    async def agenerate_embeddings(
        self, text_chunks: list[str]
    ) -> list[np.ndarray]:
        if not self.api_key:
            print("Error: API key not provided for RemoteEmbedder.")
            return []

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        json_data = {"input": text_chunks, "model": self.model_name}

        async with httpx.AsyncClient() as client:
            for attempt in range(self.max_retries):
                try:
                    response = await client.post(
                        self.api_url,
                        json=json_data,
                        headers=headers,
                        timeout=self.timeout,
                    )
                    response.raise_for_status()
                    data = response.json()
                    embeddings = [
                        np.array(item["embedding"]) for item in data["data"]
                    ]
                    return embeddings
                except httpx.RequestError as e:
                    print(
                        f"Request failed (attempt {attempt + 1}/{self.max_retries}): {e}"
                    )
                    if attempt + 1 == self.max_retries:
                        print("Max retries reached. Giving up.")
                        return []
                    await asyncio.sleep(2**attempt)  # Exponential backoff
                except httpx.HTTPStatusError as e:
                    print(
                        f"HTTP error (attempt {attempt + 1}/{self.max_retries}): {e.response.status_code} - {e.response.text}"
                    )
                    # Don't retry on client errors like 4xx
                    if e.response.status_code < 500:
                        return []
                    if attempt + 1 == self.max_retries:
                        print("Max retries reached. Giving up.")
                        return []
                    await asyncio.sleep(2**attempt)
        return []

    def generate_embeddings(self, text_chunks: list[str]) -> list[np.ndarray]:
        """
        Provides a synchronous interface for generating embeddings.
        This method is a wrapper around the async `agenerate_embeddings` method.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # 'RuntimeError: There is no current event loop...'
            loop = None

        if loop and loop.is_running():
            # If an event loop is running, schedule the coroutine and wait for it.
            # This is a simplified approach; complex applications might need a more robust solution.
            future = asyncio.ensure_future(self.agenerate_embeddings(text_chunks))
            # This is a blocking call, which is not ideal in an async context,
            # but it's a bridge for synchronous callers.
            return future.result()
        else:
            # If no event loop is running, create a new one.
            return asyncio.run(self.agenerate_embeddings(text_chunks))


def get_embedder(backend: str = "local", **kwargs) -> Embedder:
    """
    Factory function to get an embedder instance based on configuration.
    """
    backend = os.getenv("EMBEDDING_BACKEND", backend).lower()

    if backend == "remote":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable not set for remote backend."
            )
        return RemoteEmbedder(api_key=api_key, **kwargs)

    if backend == "local":
        if not SENTENCE_TRANSFORMER_AVAILABLE:
            print(
                "Warning: 'local' backend selected but sentence-transformers is not available. "
                "Consider installing it or using the 'remote' backend."
            )
            # Fallback to remote if local is not available but remote could be configured
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                print("Falling back to remote embedder.")
                return RemoteEmbedder(api_key=api_key, **kwargs)
            raise ImportError(
                "Local embedder is unavailable and no remote API key is configured for fallback."
            )
        return LocalEmbedder(**kwargs)

    raise ValueError(f"Unknown embedding backend: {backend}")


if __name__ == "__main__":
    sample_chunks = [
        "This is a test document.",
        "This is another test document.",
    ]

    print("--- Testing Local Embedder ---")
    if SENTENCE_TRANSFORMER_AVAILABLE:
        try:
            local_embedder = get_embedder("local")
            embeddings = local_embedder.generate_embeddings(sample_chunks)
            if embeddings:
                print(f"Generated {len(embeddings)} local embeddings.")
                print(f"Shape of first embedding: {embeddings[0].shape}")
            else:
                print("Local embedding failed.")
        except (ImportError, ValueError) as e:
            print(e)
    else:
        print(
            "Skipping local embedder test: sentence_transformers not available."
        )

    print("\n--- Testing Remote Embedder ---")
    if os.getenv("OPENAI_API_KEY"):
        try:
            remote_embedder = get_embedder("remote")
            embeddings = remote_embedder.generate_embeddings(sample_chunks)
            if embeddings:
                print(f"Generated {len(embeddings)} remote embeddings.")
                print(f"Shape of first embedding: {embeddings[0].shape}")
            else:
                print("Remote embedding failed.")
        except (ValueError, httpx.RequestError) as e:
            print(f"Remote embedder test failed: {e}")
    else:
        print("Skipping remote embedder test: OPENAI_API_KEY not set.")

    print("\n--- Testing Fallback ---")
    # Simulate sentence-transformers not being available
    if not SENTENCE_TRANSFORMER_AVAILABLE and os.getenv("OPENAI_API_KEY"):
        print("Simulating fallback from local to remote.")
        try:
            fallback_embedder = get_embedder("local")
            print(
                f"Successfully created a {type(fallback_embedder).__name__} via fallback."
            )
            embeddings = fallback_embedder.generate_embeddings(sample_chunks)
            if embeddings:
                print("Fallback embedder generated embeddings successfully.")
            else:
                print("Fallback embedder failed to generate embeddings.")
        except (ImportError, ValueError) as e:
            print(f"Fallback test failed: {e}")
    else:
        print(
            "Skipping fallback test: either sentence_transformers is available or OPENAI_API_KEY is not set."
        )
