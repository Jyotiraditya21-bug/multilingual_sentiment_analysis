import os
import sys

import pytest
from pydantic import ValidationError

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.main import BatchPredictRequest, PredictRequest, health_check


def test_predict_request_validation():
    req = PredictRequest(text="Great product!", language="en")
    assert req.text == "Great product!"
    assert req.language == "en"

    with pytest.raises(ValidationError):
        PredictRequest(text="")


def test_batch_predict_request_bounds():
    req = BatchPredictRequest(texts=["good", "bad"])
    assert len(req.texts) == 2

    with pytest.raises(ValidationError):
        BatchPredictRequest(texts=[])

    with pytest.raises(ValidationError):
        BatchPredictRequest(texts=["item"] * 65)


def test_health_check_uninitialized():
    res = health_check()
    assert res["status"] == "uninitialized"
    assert res["initialized"] is False
