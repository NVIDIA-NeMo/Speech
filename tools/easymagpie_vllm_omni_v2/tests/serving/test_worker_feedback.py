# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Worker feedback regressions against the pinned Omni hooks."""
from types import SimpleNamespace
from typing import Any, Callable, NoReturn

import numpy as np
import pytest
import torch
from easymagpie_vllm_omni.cfg_pairing import CFGPair
from easymagpie_vllm_omni.runner import EasyMagpieGPUARModelRunner
from vllm_omni.worker.gpu_ar_model_runner import GPUARModelRunner


def make_runner(postprocess: Callable[..., dict[str, Any]] | None = None) -> EasyMagpieGPUARModelRunner:
    """Build an uninitialized runner with a stub model and two scheduled requests.

    Args:
        postprocess: Model postprocess hook. Defaults to one returning the last
            hidden row as the ``last_audio_codes`` feedback.

    Returns:
        A runner whose batch holds requests ``b`` and ``a`` with spans of two and
        one token.
    """
    runner = object.__new__(EasyMagpieGPUARModelRunner)
    runner.model = SimpleNamespace(
        strict_worker_feedback=True,
        has_postprocess=True,
        has_phoneme=False,
        gpu_resident_buffer_keys={("gpu_state", "last_audio_codes"), ("gpu_state", "last_phoneme_token")},
        postprocess=postprocess or (lambda h, **kw: _feedback(h)),
    )
    runner.requests = {rid: SimpleNamespace() for rid in ("a", "b")}
    runner.input_batch = SimpleNamespace(req_ids=["b", "a"])
    runner.query_start_loc = SimpleNamespace(cpu=np.array([0, 2, 3]))
    runner.model_intermediate_buffer = {}
    return runner


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_feedback_snapshot_owns_declared_tensor(device: str) -> None:
    """Verify declared feedback tensors are cloned on their device and metadata is published.

    Args:
        device: Device of the source feedback tensor.
    """
    _skip_without_cuda(device)
    runner = make_runner()
    source = torch.tensor([[1, 2]], device=device)
    runner._update_intermediate_buffer("a", {"gpu_state": {"last_audio_codes": source}, "offset": 3})
    stored = _stored(runner, "a")
    source.fill_(9)
    assert stored.device == source.device
    assert stored.dtype == source.dtype and stored.shape == source.shape
    assert stored.tolist() == [[1, 2]]
    assert runner.requests["a"].additional_information_cpu["offset"] == 3


def test_feedback_exception_escapes_and_latches_before_successor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a postprocess failure propagates and blocks later execute and sample calls.

    Args:
        monkeypatch: Fixture used to record base-runner entry points.
    """

    def fail(
        h: torch.Tensor,
        **kwargs: Any,
    ) -> NoReturn:
        """Fail the postprocess hook unconditionally.

        Args:
            h: Scheduled hidden-state span.
            **kwargs: Forwarded multimodal outputs and request feedback.

        Raises:
            ValueError: Always.
        """
        raise ValueError("broken feedback")

    runner = make_runner(fail)
    with pytest.raises(ValueError, match="broken feedback"):
        runner._process_additional_information_updates(torch.ones(3, 2), {}, np.array([2, 1]), SimpleNamespace())
    calls = []
    monkeypatch.setattr(GPUARModelRunner, "execute_model", lambda *a, **k: calls.append("execute"))
    monkeypatch.setattr(GPUARModelRunner, "sample_tokens", lambda *a, **k: calls.append("sample"))
    for entry in (runner.execute_model, runner.sample_tokens):
        with pytest.raises(RuntimeError, match="unusable"):
            entry(None)
    assert not calls


def test_feedback_span_tail_and_payload_suppression(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify each request stores the tail of its own span when downstream payloads are suppressed.

    Args:
        monkeypatch: Fixture used to disable downstream stage payloads.
    """
    runner = make_runner()
    monkeypatch.setattr(runner, "_request_needs_downstream_stage_payload", lambda rid: False)
    runner._process_additional_information_updates(
        torch.tensor([[1, 2], [3, 4], [5, 6], [99, 99]]),
        {},
        np.array([2, 1]),
        SimpleNamespace(),
        req_ids_filter=set(),
    )
    assert _stored(runner, "b").tolist() == [[3, 4]]
    assert _stored(runner, "a").tolist() == [[5, 6]]


@pytest.mark.parametrize(
    "update",
    [
        {},
        {"last_audio_codes": torch.ones(1, 2)},
        {"gpu_state": {}},
        {"gpu_state": {"last_audio_codes": torch.ones(2, 2)}},
    ],
    ids=["empty", "flat", "no_codes", "two_rows"],
)
def test_missing_feedback_is_failure(update: dict[str, Any]) -> None:
    """Verify a postprocess update without the required one-row feedback raises and latches.

    Args:
        update: Postprocess update that lacks valid feedback.
    """
    runner = make_runner(lambda *a, **k: update)
    with pytest.raises(RuntimeError, match="last_audio_codes"):
        runner._process_additional_information_updates(torch.ones(3, 2), {}, np.array([2, 1]), SimpleNamespace())
    assert runner._feedback_failure is not None
    assert not runner.model_intermediate_buffer


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_control_aligned_before_bookkeeping(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
) -> None:
    """Verify CFG control rows receive their public partner's sampled token before base bookkeeping.

    Args:
        monkeypatch: Fixture used to capture base bookkeeping input.
        device: Device of the sampled token tensor.
    """
    _skip_without_cuda(device)
    runner = make_runner()
    pair = CFGPair.create("a")
    runner.input_batch.req_ids = [pair.unconditional_id, "b", "a"]
    runner.requests[pair.unconditional_id] = SimpleNamespace(
        additional_information_cpu=pair.metadata(pair.unconditional_id)
    )
    runner.discard_request_mask = SimpleNamespace(np=np.array([False, False, False]))
    sampled = SimpleNamespace(sampled_token_ids=torch.tensor([[9], [8], [7]], device=device))
    seen = []
    monkeypatch.setattr(
        GPUARModelRunner,
        "_bookkeeping_sync",
        lambda self, step, out, *args: seen.append(out.sampled_token_ids.clone()),
    )
    runner._bookkeeping_sync(SimpleNamespace(), sampled, None, torch.ones(5, 2), 5)
    assert seen[0].tolist() == [[7], [8], [7]]


@pytest.mark.parametrize("failed_key", ["last_audio_codes", "last_phoneme_token"])
def test_storage_failure_after_partial_commit_latches(
    monkeypatch: pytest.MonkeyPatch,
    failed_key: str,
) -> None:
    """Verify a storage failure after a partial commit latches the worker as unusable.

    Args:
        monkeypatch: Fixture used to replace the storage helper.
        failed_key: Feedback key whose storage fails after the first request commits.
    """
    runner = make_runner(lambda h, **kw: _feedback(h, phoneme=True))
    runner.model.has_phoneme = True
    original = runner._store_value
    calls = []

    def store(
        dest: dict[str, Any],
        key: str,
        value: Any,
        keys: set[str],
    ) -> None:
        """Record the stored key and fail once the first request has committed.

        Args:
            dest: Buffer dictionary receiving the value.
            key: Feedback key being stored.
            value: Feedback value being stored.
            keys: Keys kept as device-resident clones.

        Raises:
            OSError: When ``key`` matches ``failed_key`` after two stores.
        """
        calls.append(key)
        if len(calls) > 2 and key == failed_key:
            raise OSError("storage failure")
        return original(dest, key, value, keys)

    monkeypatch.setattr(runner, "_store_value", store)
    with pytest.raises(OSError, match="storage failure"):
        runner._process_additional_information_updates(torch.ones(3, 2), {}, np.array([2, 1]), SimpleNamespace())
    assert _stored(runner, "b").tolist() == [[1.0, 1.0]]
    # A new request identity cannot make this worker healthy again.
    runner.input_batch.req_ids = ["fresh"]
    with pytest.raises(RuntimeError, match="unusable"):
        runner.execute_model(None)
    runner.model_intermediate_buffer.clear()  # Cleanup remains possible.
    assert make_runner()._check_feedback_health() is None


def test_inline_builder_commits_once_and_passes_result_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the inline output builder commits feedback once and marks postprocess as applied.

    Args:
        monkeypatch: Fixture used to capture the base builder's marker argument.
    """
    calls = []
    runner = make_runner(lambda h, **kw: calls.append(h.clone()) or _feedback(h))
    markers = []
    monkeypatch.setattr(
        GPUARModelRunner,
        "_build_omni_model_runner_output_from_snapshot",
        lambda self, **kw: markers.append(kw["postprocess_already_applied"]) or "output",
    )
    kwargs = _step_kwargs()
    assert runner._build_omni_model_runner_output_from_snapshot(**kwargs) == "output"
    assert len(calls) == 2 and markers == [True]
    runner._build_omni_model_runner_output_from_snapshot(**kwargs, postprocess_already_applied=True)
    assert len(calls) == 2
    assert "postprocess_already_applied" not in kwargs


def test_async_output_commits_once_on_the_calling_thread_without_downstream_consumer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the async output path commits feedback before the result is built, exactly once.

    The base runner skips this commit when no request of the step has a downstream consumer.

    Args:
        monkeypatch: Fixture used to capture the base builder's marker argument.
    """
    calls = []
    runner = make_runner(lambda h, **kw: calls.append(h.clone()) or _feedback(h))
    runner._resolve_pooler_payload_req_ids = lambda ids: pytest.fail("feedback must not depend on output routing")
    markers = []
    monkeypatch.setattr(
        GPUARModelRunner,
        "_build_omni_model_runner_output_from_snapshot",
        lambda self, **kw: markers.append(kw["postprocess_already_applied"]) or "output",
    )
    kwargs = _step_kwargs()
    eager = {
        key: kwargs[key]
        for key in (
            "hidden_states",
            "multimodal_outputs",
            "num_scheduled_tokens_np",
            "scheduler_output",
            "req_ids_output_copy",
            "query_start_loc_cpu",
        )
    }
    applied = runner._maybe_run_eager_omni_postprocess_before_async_output(**eager)
    assert applied is True
    assert _stored(runner, "b").tolist() == [[2.0, 2.0]] and _stored(runner, "a").tolist() == [[3.0, 3.0]]
    # The base runner hands the marker to the result builder, which runs on the output thread.
    runner._build_omni_model_runner_output_from_snapshot(**kwargs, postprocess_already_applied=applied)
    assert len(calls) == 2 and markers == [True]


def test_async_output_commit_failure_latches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a failed commit on the async output path blocks the next step.

    Args:
        monkeypatch: Fixture used to record base-runner entry points.
    """
    runner = make_runner(lambda *a, **k: {})
    kwargs = _step_kwargs()
    del kwargs["req_id_to_index_output_copy"]
    with pytest.raises(RuntimeError, match="last_audio_codes"):
        runner._maybe_run_eager_omni_postprocess_before_async_output(**kwargs)
    calls = []
    monkeypatch.setattr(GPUARModelRunner, "execute_model", lambda *a, **k: calls.append("execute"))
    monkeypatch.setattr(GPUARModelRunner, "sample_tokens", lambda *a, **k: calls.append("sample"))
    for entry in (runner.execute_model, runner.sample_tokens):
        with pytest.raises(RuntimeError, match="unusable"):
            entry(None)
    assert not calls


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_scheduling_mode_selects_the_commit_path(async_scheduling: bool) -> None:
    """Verify sync scheduling builds results inline and async scheduling uses the async output path.

    Args:
        async_scheduling: Whether the stage schedules asynchronously.
    """
    from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration as Model

    runner = make_runner()
    for flag in ("use_async_omni_output", "eager_omni_postprocess_before_async_output", "strict_worker_feedback"):
        setattr(runner.model, flag, getattr(Model, flag))
    runner.use_async_scheduling = async_scheduling
    runner.speculative_config = None
    runner.model_config = SimpleNamespace(async_chunk=True)
    assert Model.strict_worker_feedback
    assert runner._should_use_async_omni_output() is async_scheduling


def test_empty_and_private_rows_do_not_commit() -> None:
    """Verify empty spans and private CFG rows neither postprocess nor store feedback."""
    calls = []
    runner = make_runner(lambda *a, **k: calls.append(True))
    private = CFGPair.create("a").unconditional_id
    runner._process_additional_information_updates(
        torch.ones(2, 2),
        {},
        np.array([0, 2]),
        SimpleNamespace(),
        req_ids=["a", private],
        query_start_loc_cpu=np.array([0, 0, 2]),
    )
    assert not calls and not runner.model_intermediate_buffer


def test_nested_and_ordinary_storage_keep_their_contract() -> None:
    """Verify declared nested keys are cloned while ordinary values keep base storage semantics."""
    runner = make_runner()
    source = torch.tensor([3])
    update = {"gpu_state": {"last_phoneme_token": source, "ordinary": source}, "metadata": "ok"}
    runner._update_intermediate_buffer("a", update)
    source.fill_(7)
    result = runner.model_intermediate_buffer["a"]
    assert result["gpu_state"]["last_phoneme_token"].tolist() == [3]
    assert result["gpu_state"]["ordinary"].tolist() == [7]  # Base CPU storage retains contiguous tensors.
    assert result["metadata"] == "ok"


@pytest.mark.parametrize("mask", [[True, False, True], [True, False, False]])
def test_discarded_control_rows(
    monkeypatch: pytest.MonkeyPatch,
    mask: list[bool],
) -> None:
    """Verify discarded CFG rows are not copied and mismatched discard masks raise.

    Args:
        monkeypatch: Fixture used to stub base bookkeeping.
        mask: Discard mask for the control, ordinary, and public rows.
    """
    runner = make_runner()
    pair = CFGPair.create("a")
    runner.input_batch.req_ids = [pair.unconditional_id, "b", "a"]
    runner.requests[pair.unconditional_id] = SimpleNamespace(
        additional_information_cpu=pair.metadata(pair.unconditional_id)
    )
    runner.discard_request_mask = SimpleNamespace(np=np.array(mask))
    sampled = SimpleNamespace(sampled_token_ids=torch.tensor([[9], [8], [7]]))
    monkeypatch.setattr(GPUARModelRunner, "_bookkeeping_sync", lambda *a, **k: None)
    if mask[0] != mask[2]:
        with pytest.raises(RuntimeError, match="discard masks disagree"):
            runner._bookkeeping_sync(None, sampled)
    else:
        runner._bookkeeping_sync(None, sampled)
    assert sampled.sampled_token_ids.tolist() == [[9], [8], [7]]


def test_real_model_postprocess_preserves_prefill_tail_and_phoneme() -> None:
    """Verify the model postprocess stores the span-tail audio codes and phoneme token per request."""
    from types import MethodType
    from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration

    runner = make_runner()
    runner.model.has_phoneme = True
    runner.model._dec_phoneme_state = torch.tensor([[10, 0], [11, 0], [12, 1], [99, 0]])
    runner.model.postprocess = MethodType(EasyMagpieTTSForConditionalGeneration.postprocess, runner.model)
    runner._process_additional_information_updates(
        torch.ones(4, 8),
        {"audio_codes": torch.tensor([[1, 2], [3, 4], [5, 6], [99, 99]])},
        np.array([2, 1]),
        SimpleNamespace(),
    )
    runner.model._dec_phoneme_state.fill_(77)  # The next step reuses these rows.
    assert _stored(runner, "b").tolist() == [[3, 4]]
    assert _stored(runner, "b", "last_phoneme_token").tolist() == [[11, 0]]
    assert _stored(runner, "a", "last_phoneme_token").tolist() == [[12, 1]]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_feedback_copy_and_dependent_read_share_stream() -> None:
    """Verify the feedback copy and a dependent read are ordered on the current CUDA stream."""
    runner = make_runner()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        source = torch.full((1, 4), 5, dtype=torch.long, device="cuda")
        runner._update_intermediate_buffer("a", {"gpu_state": {"last_audio_codes": source}})
        source.fill_(8)
        dependent = _stored(runner, "a") + 1
    stream.synchronize()
    assert dependent.tolist() == [[6, 6, 6, 6]]


def test_multiple_reordered_pairs_use_sampled_request_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify reordered CFG pairs copy sampled tokens by request row, not token count.

    Args:
        monkeypatch: Fixture used to capture base bookkeeping input.
    """
    runner = make_runner()
    pairs = [CFGPair.create("a"), CFGPair.create("b")]
    ids = [pairs[1].unconditional_id, "a", "ordinary", pairs[0].unconditional_id, "b"]
    runner.input_batch.req_ids = ids
    for pair in pairs:
        runner.requests[pair.unconditional_id] = SimpleNamespace(
            additional_information_cpu=pair.metadata(pair.unconditional_id)
        )
    runner.discard_request_mask = SimpleNamespace(np=np.zeros(len(ids), dtype=bool))
    sampled = SimpleNamespace(sampled_token_ids=torch.tensor([[90], [10], [30], [80], [20]]))
    observed = []
    monkeypatch.setattr(
        GPUARModelRunner,
        "_bookkeeping_sync",
        lambda self, step, output, *a: observed.append(output.sampled_token_ids.tolist()),
    )
    runner._bookkeeping_sync(SimpleNamespace(num_scheduled_tokens=dict(zip(ids, [3, 2, 1, 2, 3]))), sampled)
    assert observed == [[[20], [10], [30], [10], [20]]]


def test_missing_request_state_cannot_mark_feedback_applied() -> None:
    """Verify missing request state raises and latches a feedback failure."""
    runner = make_runner()
    del runner.requests["a"]
    with pytest.raises(RuntimeError, match="request state is missing"):
        runner._process_additional_information_updates(torch.ones(3, 2), {}, np.array([2, 1]), SimpleNamespace())
    assert runner._feedback_failure is not None


def test_local_dispatch_rejects_successor_after_failed_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a queued successor on the same dispatch thread is rejected after a failed commit.

    Args:
        monkeypatch: Fixture used to record base execute calls.
    """
    from concurrent.futures import ThreadPoolExecutor

    runner = make_runner(lambda *a, **k: (_ for _ in ()).throw(ValueError("dispatch failure")))
    mutations = []
    monkeypatch.setattr(GPUARModelRunner, "execute_model", lambda *a, **k: mutations.append("execute"))
    with ThreadPoolExecutor(max_workers=1) as dispatch:
        first = dispatch.submit(
            runner._process_additional_information_updates,
            torch.ones(3, 2),
            {},
            np.array([2, 1]),
            SimpleNamespace(),
        )
        second = dispatch.submit(runner.execute_model, SimpleNamespace(request_id="fresh"))
        with pytest.raises(ValueError, match="dispatch failure"):
            first.result(timeout=5)
        with pytest.raises(RuntimeError, match="unusable"):
            second.result(timeout=5)
    assert not mutations


def _step_kwargs() -> dict[str, Any]:
    """Build the result-builder arguments of a step with requests ``b`` (two rows) and ``a`` (one row).

    Returns:
        Keyword arguments naming the rows ``[[1, 1], [2, 2], [3, 3]]`` by request.
    """
    return dict(
        hidden_states=torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]),
        multimodal_outputs={},
        num_scheduled_tokens_np=np.array([2, 1]),
        scheduler_output=SimpleNamespace(),
        req_ids_output_copy=["b", "a"],
        req_id_to_index_output_copy={"b": 0, "a": 1},
        query_start_loc_cpu=np.array([0, 2, 3]),
    )


def _feedback(hidden: torch.Tensor, phoneme: bool = False) -> dict[str, Any]:
    """Build a postprocess update holding the span tail as feedback.

    Args:
        hidden: Scheduled hidden-state span of one request.
        phoneme: Whether the update also carries phoneme feedback.

    Returns:
        A postprocess update in the layout of the model.
    """
    state = {"last_audio_codes": hidden[-1:]}
    if phoneme:
        state["last_phoneme_token"] = hidden[-1:, :1]
    return {"gpu_state": state}


def _stored(runner: EasyMagpieGPUARModelRunner, request_id: str, key: str = "last_audio_codes") -> torch.Tensor:
    """Return one stored feedback tensor of a request.

    Args:
        runner: Runner holding the request state.
        request_id: Request whose feedback is read.
        key: Feedback name.

    Returns:
        The tensor the runner stored for the request.
    """
    return runner.model_intermediate_buffer[request_id]["gpu_state"][key]


def _skip_without_cuda(device: str) -> None:
    """Skip a CUDA case on a host without CUDA.

    Args:
        device: Device requested by the test case.
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
