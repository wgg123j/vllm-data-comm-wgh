# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock

import pytest

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
    LwdEdgeEngineCore,
)
from vllm.v1.lwd_control.control_scheduler.lwd_base_engine import LwdBaseEngineCore
from vllm.v1.lwd_control.lwd_comm.lwd_messages import LwdCloudParamsNotify


@pytest.mark.parametrize(
    ("sampling", "message"),
    [
        (
            SamplingParams(
                structured_outputs=StructuredOutputsParams(json_object=True)
            ),
            "structured_outputs",
        ),
        (SamplingParams(logprobs=0), "logprobs"),
        (SamplingParams(logit_bias={1: 1.0}), "logit_bias"),
        (SamplingParams(allowed_token_ids=[1]), "allowed_token_ids"),
    ],
)
def test_rejected_edge_request_does_not_block_next_request(
    sampling, message, monkeypatch
):
    engine = object.__new__(LwdEdgeEngineCore)
    engine._lwd_cloud_params = {
        0: LwdCloudParamsNotify(8192, 128, 0, supports_structured_outputs=False)
    }
    preprocess = Mock()
    monkeypatch.setattr(LwdBaseEngineCore, "preprocess_add_request", preprocess)
    rejected = Mock(spec=EngineCoreRequest, sampling_params=sampling)
    with pytest.raises(VLLMValidationError, match=message):
        engine.preprocess_add_request(rejected)
    preprocess.assert_not_called()

    valid = Mock(spec=EngineCoreRequest, sampling_params=SamplingParams())
    assert engine.preprocess_add_request(valid) is preprocess.return_value
    preprocess.assert_called_once_with(valid)
