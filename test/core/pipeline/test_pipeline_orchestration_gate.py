# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import copy
import gc
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from haystack import Pipeline, component
from haystack.core.errors import BreakpointException, PipelineRuntimeError
from haystack.core.pipeline.breakpoint import HAYSTACK_PIPELINE_SNAPSHOT_SAVE_ENABLED, load_pipeline_snapshot
from haystack.dataclasses.breakpoints import Breakpoint

NODE_NAMES = (
    "request_normalizer",
    "retriever",
    "document_filter",
    "reranker",
    "prompt_builder",
    "model",
    "answer_builder",
    "citation_formatter",
)

CONCURRENT_REQUESTS = 500
MEMORY_ITERATIONS = 10_000
OVERHEAD_TARGET_MS = 8.0
OVERHEAD_CONCESSION_MS = 12.0
MEMORY_GROWTH_LIMIT = 0.10
CHECKPOINT_NODE = NODE_NAMES[3]


@dataclass
class NodeInvocation:
    node: str
    stage: int
    request_id: str
    input_packet: dict[str, Any]
    output_packet: dict[str, Any] | None = None
    failed: bool = False


class GateRecorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.invocations: list[NodeInvocation] = []

    def start(self, node: str, stage: int, request_id: str, input_packet: dict[str, Any]) -> NodeInvocation:
        invocation = NodeInvocation(
            node=node, stage=stage, request_id=request_id, input_packet=copy.deepcopy(input_packet)
        )
        with self._lock:
            self.invocations.append(invocation)
        return invocation

    def for_request(self, request_id: str, node: str | None = None) -> list[NodeInvocation]:
        return [
            invocation
            for invocation in self.invocations
            if invocation.request_id == request_id and (node is None or invocation.node == node)
        ]

    def successful_outputs(self, request_id: str, node: str) -> list[dict[str, Any]]:
        return [
            invocation.output_packet
            for invocation in self.for_request(request_id, node)
            if invocation.output_packet is not None
        ]


class OnceFailure:
    def __init__(self, request_id: str, node: str) -> None:
        self.request_id = request_id
        self.node = node
        self._attempts: dict[tuple[str, str], int] = {}
        self._lock = threading.Lock()

    def should_fail(self, request_id: str, node: str) -> bool:
        key = (request_id, node)
        with self._lock:
            attempt = self._attempts.get(key, 0) + 1
            self._attempts[key] = attempt
            return key == (self.request_id, self.node) and attempt == 1


@component
class OrchestrationGateNode:
    def __init__(self, node_name: str, stage: int, recorder: GateRecorder, failure: OnceFailure | None = None) -> None:
        self.node_name = node_name
        self.stage = stage
        self.recorder = recorder
        self.failure = failure

    @component.output_types(packet=dict[str, Any])
    def run(self, packet: dict[str, Any]) -> dict[str, dict[str, Any]]:
        request_id = packet["request_id"]
        invocation = self.recorder.start(self.node_name, self.stage, request_id, packet)

        if self.failure is not None and self.failure.should_fail(request_id, self.node_name):
            invocation.failed = True
            raise RuntimeError(f"Injected failure at {self.node_name}")

        output = dict(packet)
        output["stage"] = self.stage + 1
        if self.stage == 1:
            output["documents"] = [{"id": f"{request_id}:doc:{index}", "score": 10 - index} for index in range(3)]
        elif "documents" in output:
            output["documents"] = [
                {**document, "score": int(document["score"]) + self.stage} for document in output["documents"]
            ]

        output["trace"] = [*packet.get("trace", []), self.node_name]
        output["answer"] = f"answer:{request_id}:{self.node_name}"
        invocation.output_packet = copy.deepcopy(output)
        return {"packet": output}


@component
class TimingNode:
    @component.output_types(packet=dict[str, Any])
    def run(self, packet: dict[str, Any]) -> dict[str, dict[str, Any]]:
        packet["stage"] = packet.get("stage", 0) + 1
        return {"packet": packet}


def build_gate_pipeline(recorder: GateRecorder, failure: OnceFailure | None = None) -> Pipeline:
    pipeline = Pipeline(max_runs_per_component=1000)
    for stage, node_name in enumerate(NODE_NAMES):
        pipeline.add_component(node_name, OrchestrationGateNode(node_name, stage, recorder, failure))
    for sender, receiver in zip(NODE_NAMES, NODE_NAMES[1:], strict=False):
        pipeline.connect(f"{sender}.packet", f"{receiver}.packet")
    return pipeline


def build_timing_pipeline() -> Pipeline:
    pipeline = Pipeline(max_runs_per_component=1000)
    for node_name in NODE_NAMES:
        pipeline.add_component(node_name, TimingNode())
    for sender, receiver in zip(NODE_NAMES, NODE_NAMES[1:], strict=False):
        pipeline.connect(f"{sender}.packet", f"{receiver}.packet")
    return pipeline


def make_request(index: int) -> dict[str, Any]:
    request_id = f"request-{index:05d}"
    return {
        NODE_NAMES[0]: {
            "packet": {
                "request_id": request_id,
                "question": f"Question {index}",
                "seed": index,
                "stage": 0,
                "documents": [],
                "trace": [],
            }
        }
    }


def assert_request_result(result: dict[str, Any], index: int) -> None:
    request_id = f"request-{index:05d}"
    packet = result[NODE_NAMES[-1]]["packet"]

    assert packet["request_id"] == request_id
    assert packet["question"] == f"Question {index}"
    assert packet["seed"] == index
    assert packet["trace"] == list(NODE_NAMES)

    documents = packet["documents"]
    assert len(documents) == 3
    assert [document["id"] for document in documents] == [f"{request_id}:doc:{index_value}" for index_value in range(3)]
    assert len({document["id"] for document in documents}) == 3


def assert_recorder_isolation(recorder: GateRecorder, index: int) -> None:
    request_id = f"request-{index:05d}"
    invocations = recorder.for_request(request_id)

    assert [invocation.node for invocation in invocations] == list(NODE_NAMES)
    assert len(invocations) == len(NODE_NAMES)

    for invocation in invocations:
        assert invocation.failed is False
        assert invocation.output_packet is not None
        assert invocation.input_packet["request_id"] == request_id
        assert invocation.output_packet["request_id"] == request_id

        document_ids = [document["id"] for document in invocation.input_packet.get("documents", [])]
        assert len(document_ids) == len(set(document_ids))
        assert all(document_id.startswith(f"{request_id}:") for document_id in document_ids)


def test_linear_pipeline_orchestration_overhead_is_within_gate():
    pipeline = build_timing_pipeline()
    request = {NODE_NAMES[0]: {"packet": {"stage": 0}}}

    for _ in range(100):
        pipeline.run(request)

    batch_means_ms: list[float] = []
    all_samples_ms: list[float] = []
    for _ in range(3):
        samples_ms: list[float] = []
        for _ in range(200):
            started_ns = time.perf_counter_ns()
            pipeline.run(request)
            samples_ms.append((time.perf_counter_ns() - started_ns) / 1_000_000)
        batch_means_ms.append(statistics.fmean(samples_ms))
        all_samples_ms.extend(samples_ms)

    overhead_ms = statistics.median(batch_means_ms)
    metrics = {
        "overhead_ms": overhead_ms,
        "batch_means_ms": batch_means_ms,
        "median_ms": statistics.median(all_samples_ms),
        "mean_ms": statistics.fmean(all_samples_ms),
        "target_ms": OVERHEAD_TARGET_MS,
        "concession_ms": OVERHEAD_CONCESSION_MS,
    }

    assert overhead_ms < OVERHEAD_TARGET_MS, metrics
    assert max(batch_means_ms) < OVERHEAD_CONCESSION_MS, metrics


def test_500_concurrent_sync_requests_keep_each_run_isolated_and_single_execution():
    recorder = GateRecorder()
    pipeline = build_gate_pipeline(recorder)
    barrier = threading.Barrier(CONCURRENT_REQUESTS)
    results: dict[int, dict[str, Any]] = {}
    errors: list[tuple[int, str]] = []

    def worker(index: int) -> None:
        try:
            barrier.wait(timeout=30)
            results[index] = pipeline.run(make_request(index))
        except Exception as error:
            errors.append((index, repr(error)))

    with ThreadPoolExecutor(max_workers=CONCURRENT_REQUESTS) as executor:
        list(executor.map(worker, range(CONCURRENT_REQUESTS)))

    assert errors == []
    assert len(results) == CONCURRENT_REQUESTS

    for index in range(CONCURRENT_REQUESTS):
        assert_request_result(results[index], index)
        assert_recorder_isolation(recorder, index)

    assert len(recorder.invocations) == CONCURRENT_REQUESTS * len(NODE_NAMES)


@pytest.mark.asyncio
async def test_500_concurrent_async_requests_keep_intermediate_results_isolated():
    recorder = GateRecorder()
    pipeline = build_gate_pipeline(recorder)

    async def run_one(index: int) -> dict[str, Any]:
        return await pipeline.run_async(make_request(index))

    results = await asyncio.gather(*(run_one(index) for index in range(CONCURRENT_REQUESTS)))

    for index, result in enumerate(results):
        assert_request_result(result, index)
        assert_recorder_isolation(recorder, index)

    assert len(recorder.invocations) == CONCURRENT_REQUESTS * len(NODE_NAMES)


def test_failed_node_checkpoint_does_not_rerun_completed_nodes_and_matches_reference():
    request_index = 90_001
    request_id = f"request-{request_index:05d}"

    reference_recorder = GateRecorder()
    reference_pipeline = build_gate_pipeline(reference_recorder)
    reference_result = reference_pipeline.run(make_request(request_index))
    reference_packet = reference_result[NODE_NAMES[-1]]["packet"]

    recorder = GateRecorder()
    failure = OnceFailure(request_id, CHECKPOINT_NODE)
    pipeline = build_gate_pipeline(recorder, failure)
    request = make_request(request_index)

    with pytest.raises(PipelineRuntimeError) as exc_info:
        pipeline.run(request, snapshot_callback=lambda snapshot: None)

    snapshot = exc_info.value.pipeline_snapshot
    assert snapshot is not None

    failed_invocations = recorder.for_request(request_id, CHECKPOINT_NODE)
    assert len(failed_invocations) == 1
    assert failed_invocations[0].failed is True

    checkpoint_index = NODE_NAMES.index(CHECKPOINT_NODE)
    for node in NODE_NAMES[:checkpoint_index]:
        assert len(recorder.for_request(request_id, node)) == 1
    for node in NODE_NAMES[checkpoint_index + 1 :]:
        assert recorder.for_request(request_id, node) == []

    resumed_result = pipeline.run(request, pipeline_snapshot=snapshot)
    resumed_packet = resumed_result[NODE_NAMES[-1]]["packet"]

    assert resumed_packet == reference_packet

    for node in NODE_NAMES[:checkpoint_index]:
        assert len(recorder.for_request(request_id, node)) == 1
    assert len(recorder.for_request(request_id, CHECKPOINT_NODE)) == 2
    for node in NODE_NAMES[checkpoint_index + 1 :]:
        assert len(recorder.for_request(request_id, node)) == 1

    for node in NODE_NAMES:
        actual_outputs = recorder.successful_outputs(request_id, node)
        expected_outputs = reference_recorder.successful_outputs(request_id, node)
        assert len(actual_outputs) == 1
        assert len(expected_outputs) == 1
        assert actual_outputs[0] == expected_outputs[0]


def test_breakpoint_resume_reproduces_every_previous_node_output_exactly():
    request_index = 90_002
    request_id = f"request-{request_index:05d}"

    reference_recorder = GateRecorder()
    reference_pipeline = build_gate_pipeline(reference_recorder)
    reference_result = reference_pipeline.run(make_request(request_index))
    reference_packet = reference_result[NODE_NAMES[-1]]["packet"]

    recorder = GateRecorder()
    pipeline = build_gate_pipeline(recorder)
    break_point = Breakpoint(component_name=CHECKPOINT_NODE, visit_count=0)

    with pytest.raises(BreakpointException) as exc_info:
        pipeline.run(make_request(request_index), break_point=break_point)

    snapshot = exc_info.value.pipeline_snapshot
    assert snapshot is not None

    resumed_result = pipeline.run(make_request(request_index), pipeline_snapshot=snapshot)
    resumed_packet = resumed_result[NODE_NAMES[-1]]["packet"]

    assert resumed_packet == reference_packet

    invocations = recorder.for_request(request_id)
    assert [invocation.node for invocation in invocations] == list(NODE_NAMES)
    assert len(invocations) == len(NODE_NAMES)

    for node in NODE_NAMES:
        actual = recorder.successful_outputs(request_id, node)
        expected = reference_recorder.successful_outputs(request_id, node)
        assert actual == expected


def test_concurrent_breakpoint_snapshots_never_resume_another_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> "FixedDateTime":
            return cls(2026, 1, 1, 0, 0, 0)

    monkeypatch.setattr("haystack.core.pipeline.breakpoint.datetime", FixedDateTime)
    monkeypatch.setenv(HAYSTACK_PIPELINE_SNAPSHOT_SAVE_ENABLED, "true")

    recorder = GateRecorder()
    pipeline = build_gate_pipeline(recorder)
    break_point = Breakpoint(component_name=CHECKPOINT_NODE, visit_count=0, snapshot_file_path=str(tmp_path))

    for index in (91_000, 91_001):
        with pytest.raises(BreakpointException):
            pipeline.run(make_request(index), break_point=break_point)

    snapshot_files = sorted(tmp_path.glob("*.json"))
    assert len(snapshot_files) == 2, f"Expected one snapshot per run, found {snapshot_files}"

    resumed_request_ids = set()
    for snapshot_file in snapshot_files:
        resumed = pipeline.run(data={}, pipeline_snapshot=load_pipeline_snapshot(snapshot_file))
        resumed_request_ids.add(resumed[NODE_NAMES[-1]]["packet"]["request_id"])

    assert resumed_request_ids == {"request-91000", "request-91001"}


def _resident_memory_kb() -> int | None:
    if sys.platform != "linux":
        return None
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return None


@pytest.mark.skipif(sys.platform != "linux", reason="The persistent-memory gate reads Linux VmRSS")
def test_ten_thousand_runs_do_not_grow_resident_memory_beyond_ten_percent():
    pipeline = build_timing_pipeline()

    for index in range(200):
        pipeline.run({NODE_NAMES[0]: {"packet": {"stage": 0, "index": index}}})

    gc.collect()
    baseline_kb = _resident_memory_kb()
    assert baseline_kb is not None

    for index in range(MEMORY_ITERATIONS):
        pipeline.run({NODE_NAMES[0]: {"packet": {"stage": 0, "index": 100_000 + index}}})

    gc.collect()
    gc.collect()
    after_kb = _resident_memory_kb()
    assert after_kb is not None

    growth_ratio = (after_kb - baseline_kb) / baseline_kb
    assert growth_ratio <= MEMORY_GROWTH_LIMIT, {
        "baseline_kb": baseline_kb,
        "after_kb": after_kb,
        "growth_ratio": growth_ratio,
        "limit": MEMORY_GROWTH_LIMIT,
    }
