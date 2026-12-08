import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app, get_docs_search, get_search
from app.rate_limit import DAY, MINUTE, RateLimiter
from tests.test_rag import REVIEWS, FakeSearch

client = TestClient(app)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def public_app(fake_llm, clock):
    """Public mode with small limits: 2 per minute, 3 per day, 4 for everyone per day."""
    app.dependency_overrides[get_settings] = lambda: Settings(
        llm_api_key="x", public_mode=True, _env_file=None
    )
    app.dependency_overrides[get_search] = lambda: FakeSearch(REVIEWS)
    app.dependency_overrides[get_docs_search] = lambda: None
    app.state.rate_limiter = RateLimiter(2, 3, 4, clock=clock)
    yield
    del app.state.rate_limiter
    # fake_llm clears app.dependency_overrides on teardown


def ask(client_ip: str, forwarded_for: str | None = None):
    header = forwarded_for if forwarded_for is not None else client_ip
    return client.post(
        "/ask", json={"question": "Si blocca?"}, headers={"X-Forwarded-For": header}
    )


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("post", "/chat", {"message": "ciao"}),
        ("post", "/chat/stream", {"message": "ciao"}),
        ("post", "/reviews/analyze", {"text": "bella app"}),
        ("get", "/reviews/1", None),
    ],
)
def test_public_mode_hides_endpoints_outside_the_demo(public_app, method, path, body):
    response = client.request(method, path, json=body)

    assert response.status_code == 404


def test_public_mode_keeps_ask_and_health(public_app):
    assert ask("1.1.1.1").status_code == 200
    assert client.get("/health").status_code == 200


def test_private_mode_has_no_limits(fake_llm):
    app.dependency_overrides[get_search] = lambda: FakeSearch(REVIEWS)
    app.dependency_overrides[get_docs_search] = lambda: None

    statuses = {ask("1.1.1.1").status_code for _ in range(10)}

    assert statuses == {200}


def test_per_minute_limit_answers_429_with_retry_after(public_app, clock):
    assert ask("1.1.1.1").status_code == 200
    clock.now += 10
    assert ask("1.1.1.1").status_code == 200

    blocked = ask("1.1.1.1")

    assert blocked.status_code == 429
    assert blocked.json() == {"detail": "Too many questions, retry later"}
    assert blocked.headers["Retry-After"] == "50"  # the first request leaves the window in 50 s


def test_limits_are_per_client(public_app):
    ask("1.1.1.1")
    ask("1.1.1.1")

    assert ask("1.1.1.1").status_code == 429
    assert ask("2.2.2.2").status_code == 200


def test_per_minute_limit_frees_up_after_a_minute(public_app, clock):
    ask("1.1.1.1")
    ask("1.1.1.1")

    clock.now += MINUTE

    assert ask("1.1.1.1").status_code == 200


def test_daily_limit_per_client(public_app, clock):
    for _ in range(3):
        assert ask("1.1.1.1").status_code == 200
        clock.now += MINUTE

    assert ask("1.1.1.1").status_code == 429
    clock.now += DAY
    assert ask("1.1.1.1").status_code == 200


def test_daily_cap_for_all_clients_together(public_app):
    for ip in ["1.1.1.1", "2.2.2.2", "3.3.3.3", "4.4.4.4"]:
        assert ask(ip).status_code == 200

    assert ask("5.5.5.5").status_code == 429


def test_forged_forwarded_entries_do_not_open_a_new_counter(public_app):
    ask("1.1.1.1")
    ask("1.1.1.1")

    # The client adds its own entry on the left; Google's front end appends the real address.
    forged = ask("1.1.1.1", forwarded_for="9.9.9.9, 1.1.1.1")

    assert forged.status_code == 429


def test_blocked_requests_do_not_count(public_app, clock):
    ask("1.1.1.1")
    ask("1.1.1.1")
    for _ in range(5):
        ask("1.1.1.1")

    clock.now += MINUTE

    assert ask("1.1.1.1").status_code == 200
