import pytest
from app.rate_limit import SlidingWindowRateLimiter
from app.schemas import QueryRequest
from pydantic import ValidationError


def test_rate_limiter_enforces_minute_window():
    limiter = SlidingWindowRateLimiter(per_minute=2, per_day=50)
    assert limiter.check("1.2.3.4")[0] is True
    assert limiter.check("1.2.3.4")[0] is True
    allowed, retry_after = limiter.check("1.2.3.4")
    assert allowed is False
    assert retry_after >= 1
    assert limiter.check("5.6.7.8")[0] is True


def test_query_request_validates_doc_id_slug():
    valid = QueryRequest(query="What is BME680 voltage?", doc_id="bosch-bme680")
    assert valid.doc_id == "bosch-bme680"

    with pytest.raises(ValidationError):
        QueryRequest(query="test", doc_id="../etc/passwd")
