import math

import pytest

from app.rag.embeddings import DIMENSIONS
from app.rag.store import validate_vector, vector_engine


def test_vector_database_is_separate():
    engine = vector_engine("postgresql+asyncpg://user@localhost:5432/agentforge")
    assert engine.url.host == "127.0.0.1"
    assert engine.url.port == 5433
    assert engine.url.database == "agentforge_vectors"


def test_vector_database_rejects_remote_credentials():
    with pytest.raises(ValueError, match="local"):
        vector_engine("postgresql+asyncpg://user@remote.example/agentforge")


@pytest.mark.parametrize("value", [0, math.nan, math.inf, -math.inf])
def test_invalid_cosine_vector(value):
    with pytest.raises(ValueError, match="nonzero"):
        validate_vector([value] + [0.0] * (DIMENSIONS - 1))


def test_wrong_vector_length():
    with pytest.raises(ValueError, match="dimensional"):
        validate_vector([1.0, 0.0])
