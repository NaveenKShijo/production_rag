from qdrant_client import AsyncQdrantClient, models

from rag_system.config import get_settings


def create_qdrant_client() -> AsyncQdrantClient:
    settings = get_settings()
    return AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=(settings.qdrant_api_key.get_secret_value() or None) if settings.qdrant_api_key else None,
    )


async def ensure_qdrant_collection(client: AsyncQdrantClient | None = None) -> None:
    """Create the child-chunk collection and its filter indexes if needed."""
    settings = get_settings()
    owns_client = client is None
    qdrant = client or create_qdrant_client()
    try:
        if not await qdrant.collection_exists(settings.qdrant_collection):
            await qdrant.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=settings.qdrant_dense_vector_size,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
                quantization_config=models.ScalarQuantization(
                    scalar=models.ScalarQuantizationConfig(
                        type=models.ScalarType.INT8,
                        quantile=0.99,
                        always_ram=False,
                    )
                ),
            )

        for field_name in ("document_id", "filename", "section_title"):
            await qdrant.create_payload_index(
                collection_name=settings.qdrant_collection,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
    finally:
        if owns_client:
            await qdrant.close()


async def main() -> None:
    await ensure_qdrant_collection()


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
