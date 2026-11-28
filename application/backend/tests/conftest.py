import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def client():
    """A TestClient that runs the FastAPI lifespan.

    Entering the TestClient as a context manager triggers the application's
    startup sequence, which seeds the model registry and experiment benchmarks
    that several endpoints depend on.
    """
    with TestClient(app) as test_client:
        yield test_client
