"""Contract tests for experiment detectors."""

from __future__ import annotations

import builtins
import inspect
import json
import logging
import math
import types
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sized
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import msgspec
import pytest
from rich.progress import Progress, TextColumn
from typing_extensions import override

import experiments.models.markov as markov_module
import experiments.models.template_frequency as template_frequency_module
from anomalog.representations import (
    SequenceRepresentationView,
    SequentialRepresentation,
)
from anomalog.sequences import (
    EntitySequenceBuilder,
    SplitLabel,
    TemplateSequence,
)
from experiments import ConfigError
from experiments.models import resolve_model_config_type
from experiments.models.base import (
    BatchExperimentDetector,
    ExperimentDetector,
    ModelManifest,
    PredictionOutcome,
    SequencePrediction,
    SequenceSummary,
    decode_experiment_model_config,
)
from experiments.models.deeplog import DeepLogModelConfig
from experiments.models.evaluate import (
    PredictionOutputConfig,
    TrainProgressHint,
    fit_detector,
    stream_predictions,
)
from experiments.models.markov import MarkovManifest, MarkovModelConfig
from experiments.models.naive_bayes import NaiveBayesModelConfig
from experiments.models.template_frequency import TemplateFrequencyModelConfig
from tests.unit.helpers import (
    InMemoryStructuredSink,
    NullStructuredParser,
    structured_line,
)

REPRESENTATION_VIEW_WINDOW_ID = 0
EXPECTED_MARKOV_NORMAL_SEQUENCE_COUNT = 2
EXPECTED_MARKOV_NORMAL_TRANSITION_COUNT = 2
EXPECTED_MARKOV_CONTEXT_VOCABULARY = 2
EXPECTED_MARKOV_TEMPLATE_VOCABULARY = 2
EXPECTED_MARKOV_LABELLED_TRANSITION_COUNT = 2
ConfigValue = str | int | float | bool | None


def _template_frequency_config(**values: ConfigValue) -> TemplateFrequencyModelConfig:
    return decode_experiment_model_config(
        {"name": "template_frequency", **values},
        config_type=TemplateFrequencyModelConfig,
    )


def _naive_bayes_config(**values: ConfigValue) -> NaiveBayesModelConfig:
    return decode_experiment_model_config(
        {"name": "naive_bayes", **values},
        config_type=NaiveBayesModelConfig,
    )


def _markov_config(**values: ConfigValue) -> MarkovModelConfig:
    return decode_experiment_model_config(
        {"name": "markov", **values},
        config_type=MarkovModelConfig,
    )


def _sequence(  # ruff: ignore[too-many-parameters]
    window_id: int,
    *,
    templates: list[str],
    label: int | None,
    split_label: SplitLabel = SplitLabel.TRAIN,
    event_labels: tuple[int | None, ...] | None = None,
    training_event_mask: tuple[bool, ...] | None = None,
    evaluation_event_mask: tuple[bool, ...] | None = None,
) -> TemplateSequence:
    sequence = TemplateSequence(
        events=[(template, [], None) for template in templates],
        label=0 if label is None else label,
        entity_ids=[f"entity-{window_id}"],
        window_id=window_id,
        split_label=split_label,
        event_labels=event_labels,
        training_event_mask=training_event_mask,
        evaluation_event_mask=evaluation_event_mask,
    )
    if label is None:
        object.__setattr__(sequence, "label", None)  # ruff: ignore[unnecessary-dunder-call]
    return sequence


def _supervised_train_sequences() -> list[TemplateSequence]:
    return [
        _sequence(1, templates=["normal login", "normal read"], label=0),
        _sequence(2, templates=["normal read", "normal read"], label=0),
        _sequence(3, templates=["panic failure", "disk failure"], label=1),
        _sequence(4, templates=["panic failure", "panic failure"], label=1),
    ]


def test_sequence_representation_view_yields_samples_and_labeled_examples() -> None:
    """Represented sequence views expose samples and `(x, y)` pairs."""
    sink = InMemoryStructuredSink(
        dataset_name="demo",
        raw_dataset_path=Path("raw.log"),
        parser=NullStructuredParser(),
        rows=[
            structured_line(
                line_order=0,
                timestamp_unix_ms=1_000,
                entity_id="node-a",
                untemplated_message_text="login ok",
                anomalous=None,
            ),
            structured_line(
                line_order=1,
                timestamp_unix_ms=1_100,
                entity_id="node-a",
                untemplated_message_text="read block",
                anomalous=None,
            ),
        ],
    )
    builder = EntitySequenceBuilder(
        sink=sink,
        infer_template=lambda text: (text, []),
        label_for_group=lambda _entity_id: 0,
        train_frac=0.0,
    )

    view = SequenceRepresentationView(
        sequences=builder,
        representation=SequentialRepresentation(),
    )

    sample = next(iter(view))
    assert sample.window_id == REPRESENTATION_VIEW_WINDOW_ID
    assert sample.entity_ids == ["node-a"]
    assert sample.split_label is SplitLabel.TEST
    assert sample.as_labeled_example() == (["login ok", "read block"], 0)
    assert list(view.iter_labeled_examples()) == [(["login ok", "read block"], 0)]


def test_fit_detector_wraps_lazy_train_stream_with_known_total() -> None:
    """Fitting should preserve laziness while exposing a train total when known."""

    @dataclass(slots=True)
    class _RecordingDetector(ExperimentDetector):
        detector_name: ClassVar[str] = "recording"
        seen_total: int | None = None
        seen_unit: str | None = None
        seen_sequences: list[TemplateSequence] = field(default_factory=list)

        def fit(
            self,
            train_sequences: Iterable[TemplateSequence],
            *,
            progress: Progress,
            logger: logging.Logger | None = None,
        ) -> None:
            del logger
            if isinstance(train_sequences, Sized):
                self.seen_total = len(train_sequences)
            last_column = progress.columns[6]
            if isinstance(last_column, TextColumn):
                self.seen_unit = last_column.text_format
            self.seen_sequences = list(
                progress.track(train_sequences, description="Recording fit"),
            )

        @override
        def predict(self, sequence: TemplateSequence) -> PredictionOutcome:
            del sequence
            return PredictionOutcome(predicted_label=0, score=0.0)

        @override
        def model_manifest(self, *, sequence_summary: SequenceSummary) -> ModelManifest:
            del sequence_summary
            return ModelManifest(
                detector=self.detector_name,
                train_sequence_count=0,
                test_sequence_count=0,
                train_label_counts={},
                test_label_counts={},
            )

    sink = InMemoryStructuredSink(
        dataset_name="demo",
        raw_dataset_path=Path("raw.log"),
        parser=NullStructuredParser(),
        rows=[
            structured_line(
                line_order=0,
                timestamp_unix_ms=1_000,
                entity_id="node-a",
                untemplated_message_text="login ok",
                anomalous=0,
            ),
            structured_line(
                line_order=1,
                timestamp_unix_ms=1_100,
                entity_id="node-b",
                untemplated_message_text="read block",
                anomalous=0,
            ),
        ],
    )
    sequences = EntitySequenceBuilder(
        sink=sink,
        infer_template=lambda text: (text, []),
        label_for_group=lambda _entity_id: 0,
        train_frac=0.5,
        test_frac=0.5,
    )
    detector = _RecordingDetector()
    logger = logging.getLogger("tests.fit_detector")

    fit_detector(
        detector=detector,
        train_sequences=(
            sequence
            for sequence in sequences
            if sequence.split_label is SplitLabel.TRAIN
        ),
        logger=logger,
        train_progress_hint=TrainProgressHint(
            total=sequences.split_count_hint().train_count,
            unit=sequences.train_sequence_count_unit_hint(),
        ),
    )

    assert detector.seen_total == 1
    assert detector.seen_unit == "entities"
    assert [sequence.entity_ids for sequence in detector.seen_sequences] == [["node-a"]]


def test_stream_predictions_only_scores_test_sequences(
    tmp_path: Path,
) -> None:
    """Streaming evaluation should write predictions for the test split only.

    Args:
        tmp_path (Path): Temporary filesystem root for the prediction stream.
    """

    @dataclass(slots=True)
    class _RecordingDetector(ExperimentDetector):
        detector_name: ClassVar[str] = "recording"
        predicted_window_ids: list[int] = field(default_factory=list)

        @override
        def fit(
            self,
            train_sequences: Iterable[TemplateSequence],
            *,
            progress: Progress,
            logger: logging.Logger | None = None,
        ) -> None:
            del train_sequences, progress, logger

        @override
        def predict(self, sequence: TemplateSequence) -> PredictionOutcome:
            self.predicted_window_ids.append(sequence.window_id)
            return PredictionOutcome(predicted_label=sequence.label, score=0.0)

        @override
        def model_manifest(self, *, sequence_summary: SequenceSummary) -> ModelManifest:
            del sequence_summary
            return ModelManifest(
                detector=self.detector_name,
                train_sequence_count=0,
                test_sequence_count=0,
                train_label_counts={},
                test_label_counts={},
            )

    sequences = [
        _sequence(1, templates=["train-a"], label=0, split_label=SplitLabel.TRAIN),
        _sequence(2, templates=["train-b"], label=1, split_label=SplitLabel.TRAIN),
        _sequence(3, templates=["test-a"], label=0, split_label=SplitLabel.TEST),
        _sequence(4, templates=["test-b"], label=1, split_label=SplitLabel.TEST),
    ]
    expected_test_window_ids = [sequence.window_id for sequence in sequences[2:]]
    expected_train_sequence_count = sum(
        1 for sequence in sequences if sequence.split_label is SplitLabel.TRAIN
    )
    expected_test_sequence_count = sum(
        1 for sequence in sequences if sequence.split_label is SplitLabel.TEST
    )
    detector = _RecordingDetector()
    predictions_path = tmp_path / "predictions.jsonl"
    logger = logging.getLogger("tests.stream_predictions")

    summary = stream_predictions(
        detector=detector,
        sequence_factory=lambda: iter(sequences),
        prediction_output=PredictionOutputConfig(
            predictions_path=predictions_path,
            write_predictions=True,
        ),
        logger=logger,
    )

    assert detector.predicted_window_ids == expected_test_window_ids
    assert summary.sequence_count == len(sequences)
    assert summary.train_sequence_count == expected_train_sequence_count
    assert summary.test_sequence_count == expected_test_sequence_count
    predictions = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [
        prediction["window_id"] for prediction in predictions
    ] == expected_test_window_ids
    assert [prediction["split_label"] for prediction in predictions] == [
        "test",
        "test",
    ]


@pytest.mark.allow_no_new_coverage
def test_sequence_prediction_to_dict_keeps_detector_fields_nested_once() -> None:
    """Sequence predictions should flatten detector fields without duplication."""
    # This protects the duplicated-field regression; the shared-field branch is
    # already exercised by neighbouring tests in this module.
    sequence = _sequence(
        1,
        templates=["test-a"],
        label=0,
        split_label=SplitLabel.TEST,
    )
    prediction = SequencePrediction.from_sequence(
        sequence,
        outcome=PredictionOutcome(predicted_label=1, score=0.5),
        detector_fields={"key_phrases": ["foo", "bar"]},
    )

    assert prediction.to_shared_dict() == {
        "window_id": 1,
        "split_label": "test",
        "label": 0,
        "predicted_label": 1,
        "score": 0.5,
        "entity_ids": ["entity-1"],
        "event_count": 1,
    }
    assert prediction.to_dict() == {
        "window_id": 1,
        "split_label": "test",
        "label": 0,
        "predicted_label": 1,
        "score": 0.5,
        "entity_ids": ["entity-1"],
        "event_count": 1,
        "key_phrases": ["foo", "bar"],
    }
    assert "detector_fields" not in prediction.to_dict()


def test_stream_predictions_logs_scored_test_sequence_counts(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Score-progress logs should count only scored test sequences.

    Args:
        tmp_path (Path): Temporary filesystem root for the prediction stream.
        caplog (pytest.LogCaptureFixture): Captured log records for the scoring run.
    """

    @dataclass(slots=True)
    class _RecordingDetector(ExperimentDetector):
        detector_name: ClassVar[str] = "recording"

        @override
        def fit(
            self,
            train_sequences: Iterable[TemplateSequence],
            *,
            progress: Progress,
            logger: logging.Logger | None = None,
        ) -> None:
            del train_sequences, progress, logger

        @override
        def predict(self, sequence: TemplateSequence) -> PredictionOutcome:
            del sequence
            return PredictionOutcome(predicted_label=0, score=0.0)

        @override
        def model_manifest(self, *, sequence_summary: SequenceSummary) -> ModelManifest:
            del sequence_summary
            return ModelManifest(
                detector=self.detector_name,
                train_sequence_count=0,
                test_sequence_count=0,
                train_label_counts={},
                test_label_counts={},
            )

    sequences = [
        _sequence(
            window_id=index,
            templates=[f"train-{index}"],
            label=0,
            split_label=SplitLabel.TRAIN,
        )
        for index in range(10_000)
    ] + [
        _sequence(
            window_id=10_000 + index,
            templates=[f"test-{index}"],
            label=0,
            split_label=SplitLabel.TEST,
        )
        for index in range(10_000)
    ]
    detector = _RecordingDetector()
    predictions_path = tmp_path / "predictions.jsonl"
    logger = logging.getLogger("tests.stream_predictions_progress")

    with caplog.at_level(logging.INFO, logger=logger.name):
        stream_predictions(
            detector=detector,
            sequence_factory=lambda: iter(sequences),
            prediction_output=PredictionOutputConfig(
                predictions_path=predictions_path,
                write_predictions=True,
            ),
            logger=logger,
        )

    assert "Processed 10000 test sequences for recording detector" in caplog.messages


def test_stream_predictions_uses_bulk_detector_interface(
    tmp_path: Path,
) -> None:
    """Streaming evaluation should delegate test scoring through bulk detectors.

    Args:
        tmp_path (Path): Temporary filesystem root for the prediction stream.
    """

    @dataclass(slots=True)
    class _BulkRecordingDetector(ExperimentDetector, BatchExperimentDetector):
        detector_name: ClassVar[str] = "recording"
        bulk_window_ids: list[int] = field(default_factory=list)

        @override
        def fit(
            self,
            train_sequences: Iterable[TemplateSequence],
            *,
            progress: Progress,
            logger: logging.Logger | None = None,
        ) -> None:
            del train_sequences, progress, logger

        @override
        def predict(self, sequence: TemplateSequence) -> PredictionOutcome:
            msg = f"unexpected per-sequence prediction for {sequence.window_id}"
            raise AssertionError(msg)

        @override
        def predict_all(
            self,
            sequences: Iterable[TemplateSequence],
        ) -> Iterator[tuple[TemplateSequence, PredictionOutcome]]:
            for sequence in sequences:
                self.bulk_window_ids.append(sequence.window_id)
                yield (
                    sequence,
                    PredictionOutcome(
                        predicted_label=sequence.label,
                        score=float(sequence.window_id),
                    ),
                )

        @override
        def model_manifest(self, *, sequence_summary: SequenceSummary) -> ModelManifest:
            del sequence_summary
            return ModelManifest(
                detector=self.detector_name,
                train_sequence_count=0,
                test_sequence_count=0,
                train_label_counts={},
                test_label_counts={},
            )

    sequences = [
        _sequence(1, templates=["train-a"], label=0, split_label=SplitLabel.TRAIN),
        _sequence(2, templates=["test-a"], label=0, split_label=SplitLabel.TEST),
        _sequence(3, templates=["test-b"], label=1, split_label=SplitLabel.TEST),
    ]
    detector = _BulkRecordingDetector()
    predictions_path = tmp_path / "predictions.jsonl"
    logger = logging.getLogger("tests.stream_predictions_bulk")

    summary = stream_predictions(
        detector=detector,
        sequence_factory=lambda: iter(sequences),
        prediction_output=PredictionOutputConfig(
            predictions_path=predictions_path,
            write_predictions=True,
        ),
        logger=logger,
    )

    assert detector.bulk_window_ids == [2, 3]
    assert summary.train_sequence_count == 1
    predictions = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
    ]
    assert summary.test_sequence_count == len(predictions)
    assert [prediction["window_id"] for prediction in predictions] == [2, 3]
    assert [prediction["score"] for prediction in predictions] == [2.0, 3.0]


def test_stream_predictions_does_not_write_predictions_by_default(
    tmp_path: Path,
) -> None:
    """Prediction streaming should default to metrics-only evaluation.

    Args:
        tmp_path (Path): Temporary filesystem root for the prediction stream.
    """

    @dataclass(slots=True)
    class _RecordingDetector(ExperimentDetector):
        detector_name: ClassVar[str] = "recording"

        @override
        def fit(
            self,
            train_sequences: Iterable[TemplateSequence],
            *,
            progress: Progress,
            logger: logging.Logger | None = None,
        ) -> None:
            del train_sequences, progress, logger

        @override
        def predict(self, sequence: TemplateSequence) -> PredictionOutcome:
            del sequence
            return PredictionOutcome(predicted_label=0, score=0.0)

        @override
        def model_manifest(self, *, sequence_summary: SequenceSummary) -> ModelManifest:
            del sequence_summary
            return ModelManifest(
                detector=self.detector_name,
                train_sequence_count=0,
                test_sequence_count=0,
                train_label_counts={},
                test_label_counts={},
            )

    sequences = [
        _sequence(1, templates=["train-a"], label=0, split_label=SplitLabel.TRAIN),
        _sequence(2, templates=["test-a"], label=0, split_label=SplitLabel.TEST),
    ]
    predictions_path = tmp_path / "predictions.jsonl"
    logger = logging.getLogger("tests.stream_predictions_default")

    summary = stream_predictions(
        detector=_RecordingDetector(),
        sequence_factory=lambda: iter(sequences),
        prediction_output=PredictionOutputConfig(
            predictions_path=predictions_path,
            write_predictions=False,
        ),
        logger=logger,
    )

    assert summary.test_sequence_count == 1
    assert not predictions_path.exists()


@pytest.mark.allow_no_new_coverage
def test_model_registries_resolve_builtins() -> None:
    """Built-in model configs register themselves by detector name."""
    # This protects experiment-layer registry wiring outside the configured
    # `anomalog` coverage target.
    assert resolve_model_config_type("deeplog") is DeepLogModelConfig
    assert resolve_model_config_type("naive_bayes") is NaiveBayesModelConfig
    assert resolve_model_config_type("markov") is MarkovModelConfig
    assert (
        resolve_model_config_type("template_frequency") is TemplateFrequencyModelConfig
    )


def test_model_registry_imports_requested_model_lazily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model resolution should import only the requested detector module.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces the module importer so the
            test can observe which model module is requested.
    """
    imported_modules: list[str] = []
    fake_name = "template_frequency_lazy_test"
    registration = types.SimpleNamespace(
        module_path="experiments.models.template_frequency",
        config_type_name="TemplateFrequencyModelConfig",
    )

    def _import_module(module_path: str) -> types.SimpleNamespace:
        imported_modules.append(module_path)
        return types.SimpleNamespace(
            TemplateFrequencyModelConfig=TemplateFrequencyModelConfig,
        )

    monkeypatch.setattr(
        "experiments.models.registry._MODEL_REGISTRATIONS",
        {fake_name: registration},
    )
    monkeypatch.setattr("experiments.models.registry.import_module", _import_module)

    resolve_model_config_type.cache_clear()
    try:
        config_type = resolve_model_config_type(fake_name)
    finally:
        resolve_model_config_type.cache_clear()

    assert config_type is TemplateFrequencyModelConfig
    assert imported_modules == ["experiments.models.template_frequency"]


def test_model_registry_reports_missing_optional_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing optional detector dependencies should fail with an install hint.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces the module importer so the
            test can simulate a missing backend dependency.
    """
    missing_dependency = ModuleNotFoundError("No module named 'deepcase'")
    missing_dependency.name = "deepcase"
    registration = types.SimpleNamespace(
        module_path="experiments.models.deepcase",
        config_type_name="DeepCaseModelConfig",
    )

    def _import_module(module_path: str) -> types.SimpleNamespace:
        del module_path
        raise missing_dependency

    monkeypatch.setattr(
        "experiments.models.registry._MODEL_REGISTRATIONS",
        {"deepcase": registration},
    )
    monkeypatch.setattr("experiments.models.registry.import_module", _import_module)

    resolve_model_config_type.cache_clear()
    try:
        with pytest.raises(
            ConfigError,
            match=r"Detector 'deepcase' requires optional backend dependencies",
        ):
            resolve_model_config_type("deepcase")
    finally:
        resolve_model_config_type.cache_clear()


@pytest.mark.allow_no_new_coverage
def test_model_configs_reject_direct_construction() -> None:
    """Model configs should be decoded so Annotated constraints are enforced."""
    # This protects the experiment config construction contract outside the
    # configured `anomalog` coverage target.
    with pytest.raises(TypeError, match="must be decoded"):
        TemplateFrequencyModelConfig(name="template_frequency")


@pytest.mark.parametrize(
    "build_detector",
    [
        lambda: _template_frequency_config(name="template_frequency").build_detector(),
        lambda: _naive_bayes_config(name="naive_bayes").build_detector(),
        lambda: _markov_config(name="markov").build_detector(),
    ],
)
def test_detectors_only_accept_one_successful_fit(
    build_detector: Callable[[], ExperimentDetector],
) -> None:
    """Detector instances should reject repeated fitting.

    Args:
        build_detector (Callable[[], ExperimentDetector]): Factory for the
            detector under test.
    """
    detector = build_detector()

    with Progress(disable=True) as progress:
        detector.fit(_supervised_train_sequences(), progress=progress)

    with (
        Progress(disable=True) as progress,
        pytest.raises(
            RuntimeError,
            match="can only be fit once",
        ),
    ):
        detector.fit(_supervised_train_sequences(), progress=progress)


@pytest.mark.allow_no_new_coverage
def test_template_frequency_detector_predictions_are_repeatable() -> None:
    """Repeated predictions from the fitted baseline should be identical."""
    # This protects experiment-layer detector determinism, which sits outside
    # the configured `anomalog` coverage target.
    detector = _template_frequency_config(name="template_frequency").build_detector()
    with Progress(disable=True) as progress:
        detector.fit(_supervised_train_sequences(), progress=progress)
    sequence = _sequence(
        20,
        templates=["panic failure", "disk failure"],
        label=1,
        split_label=SplitLabel.TEST,
    )

    first = detector.predict(sequence)
    second = detector.predict(sequence)

    assert first == second


def test_template_frequency_detector_pure_test_predictions_skip_mask_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure test predictions should not rebuild evaluation masks.

    Args:
        monkeypatch (pytest.MonkeyPatch): Test double used to ensure the mask
            helper is never called on a pure test sequence.
    """
    detector = _template_frequency_config(name="template_frequency").build_detector()
    with Progress(disable=True) as progress:
        detector.fit(_supervised_train_sequences(), progress=progress)
    sequence = _sequence(
        21,
        templates=["panic failure", "disk failure"],
        label=1,
        split_label=SplitLabel.TEST,
    )

    def _should_not_be_called(_sequence: TemplateSequence) -> tuple[str, ...]:
        msg = "mask helper should not be called for pure test sequences"
        raise AssertionError(msg)

    monkeypatch.setattr(
        template_frequency_module,
        "_eligible_evaluation_templates",
        _should_not_be_called,
    )

    first = detector.predict(sequence)
    second = detector.predict(sequence)

    assert first == second


def test_template_frequency_detector_scores_labelled_pure_test_sequences_in_one_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure test sequences with labels should score and record metrics together.

    Args:
        monkeypatch (pytest.MonkeyPatch): Test double used to block the
            evaluation-mask helper so the regression exercises the fast path.
    """
    expected_event_count = 2
    detector = _template_frequency_config(name="template_frequency").build_detector()
    with Progress(disable=True) as progress:
        detector.fit(_supervised_train_sequences(), progress=progress)
    sequence = _sequence(
        22,
        templates=["panic failure", "disk failure"],
        label=1,
        split_label=SplitLabel.TEST,
        event_labels=(1, 0),
    )

    monkeypatch.setattr(
        template_frequency_module,
        "_eligible_evaluation_templates",
        lambda _sequence: pytest.fail(
            "pure test sequences should not rebuild evaluation masks",
        ),
    )

    prediction = detector.predict(sequence)
    metrics = msgspec.to_builtins(detector.run_metrics(run_metrics={}))

    assert prediction.predicted_label in {0, 1}
    assert metrics["event_level_detection"]["events_seen"] == expected_event_count


@pytest.mark.allow_no_new_coverage
def test_template_frequency_detector_learns_threshold_from_normal_train_scores() -> (
    None
):
    """Template-frequency defaults should calibrate against train normal scores."""
    # This protects experiment-layer threshold calibration outside the
    # configured `anomalog` coverage target.
    detector = _template_frequency_config(
        name="template_frequency",
    ).build_detector()
    train_sequences = _supervised_train_sequences()
    with Progress(disable=True) as progress:
        detector.fit(train_sequences, progress=progress)

    normal_scores = [
        detector.score(
            _sequence(
                100 + index,
                templates=sequence.templates,
                label=0,
                split_label=SplitLabel.TEST,
            ),
        )
        for index, sequence in enumerate(train_sequences)
        if sequence.label == 0
    ]
    anomalous_sequence = _sequence(
        23,
        templates=["novel panic", "novel panic"],
        label=1,
        split_label=SplitLabel.TEST,
    )

    assert detector.threshold_source == "train_score_quantile"
    assert detector.event_score_threshold == pytest.approx(detector.score_threshold)
    assert detector.event_threshold_source == detector.threshold_source
    assert detector.score_threshold <= max(normal_scores)
    assert detector.predict(train_sequences[0]).predicted_label == 0
    assert detector.predict(anomalous_sequence).predicted_label == 1


def test_template_frequency_detector_treats_missing_labels_as_normal() -> None:
    """Template-frequency calibration should accept missing labels as normal."""
    detector = _template_frequency_config(
        name="template_frequency",
    ).build_detector()
    train_sequences = [
        _sequence(40, templates=["normal login"], label=None),
        _sequence(41, templates=["normal read"], label=None),
        _sequence(42, templates=["panic failure"], label=1),
    ]

    with Progress(disable=True) as progress:
        detector.fit(train_sequences, progress=progress)

    assert detector.threshold_source == "train_score_quantile"
    assert detector.event_score_threshold == pytest.approx(detector.score_threshold)
    assert detector.event_threshold_source == detector.threshold_source
    assert detector.predict(train_sequences[0]).predicted_label == 0


def test_template_frequency_detector_skips_event_metrics_for_train_sequences() -> None:
    """Train-split predictions should not record event-level metrics."""
    detector = _template_frequency_config(
        name="template_frequency",
    ).build_detector()
    train_sequence = _sequence(
        43,
        templates=["normal login", "normal read"],
        label=0,
        split_label=SplitLabel.TRAIN,
        event_labels=(0, 0),
    )

    with Progress(disable=True) as progress:
        detector.fit(
            [_sequence(44, templates=["normal read"], label=0)],
            progress=progress,
        )

    detector.predict(train_sequence)

    assert detector.run_metrics(run_metrics={}) is None


def test_template_frequency_detector_uses_event_masks_for_fit_and_scoring() -> None:
    """Template-frequency should honour DeepLog-style train and eval masks."""
    detector = _template_frequency_config(
        name="template_frequency",
    ).build_detector()
    expected_total_events = 2
    train_sequence = _sequence(
        40,
        templates=["normal login", "panic failure", "normal read"],
        label=1,
        split_label=SplitLabel.TRAIN,
        training_event_mask=(True, False, True),
    )
    test_sequence = _sequence(
        41,
        templates=["normal login", "rare failure"],
        label=1,
        split_label=SplitLabel.TEST,
        evaluation_event_mask=(False, True),
    )

    with Progress(disable=True) as progress:
        detector.fit([train_sequence], progress=progress)

    assert detector.total_events == expected_total_events
    assert detector.template_counts == Counter(
        {
            "normal login": 1,
            "normal read": 1,
        },
    )
    assert detector.score(test_sequence) == pytest.approx(math.log(4.0))


def test_template_frequency_detector_reports_event_level_metrics() -> None:
    """Template-frequency event metrics should count events, not sequences."""
    detector = _template_frequency_config(
        name="template_frequency",
    ).build_detector()
    train_sequences = [
        _sequence(
            50,
            templates=["normal login", "normal read", "normal read"],
            label=0,
            split_label=SplitLabel.TRAIN,
            training_event_mask=(True, True, True),
        ),
        _sequence(
            51,
            templates=["normal read", "normal login"],
            label=0,
            split_label=SplitLabel.TRAIN,
            training_event_mask=(True, True),
        ),
    ]
    test_sequences = [
        _sequence(
            60,
            templates=["normal login", "panic failure", "normal read"],
            label=1,
            split_label=SplitLabel.TEST,
            event_labels=(0, 1, 0),
            evaluation_event_mask=(True, True, True),
        ),
        _sequence(
            61,
            templates=["normal read", "normal read"],
            label=0,
            split_label=SplitLabel.TEST,
            event_labels=(0, 0),
            evaluation_event_mask=(True, True),
        ),
    ]

    with Progress(disable=True) as progress:
        detector.fit(train_sequences, progress=progress)
    for sequence in test_sequences:
        detector.predict(sequence)

    expected_event_count = sum(len(sequence.events) for sequence in test_sequences)
    expected_anomalous_event_count = 1
    manifest = detector.model_manifest(
        sequence_summary=SequenceSummary(
            sequence_count=4,
            train_sequence_count=2,
            test_sequence_count=2,
            train_label_counts={0: 2},
            test_label_counts={0: 1, 1: 1},
        ),
    )
    metrics = msgspec.to_builtins(detector.run_metrics(run_metrics={}))
    event_metrics = metrics["event_level_detection"]

    assert manifest.event_score_threshold >= 0.0
    assert manifest.event_threshold_source == "train_event_score_quantile"
    assert event_metrics["events_seen"] == expected_event_count
    assert event_metrics["events_eligible"] == expected_event_count
    assert event_metrics["events_seen"] > len(test_sequences)
    assert event_metrics["anomalous_event_count"] == expected_anomalous_event_count
    assert (
        event_metrics["tp"]
        + event_metrics["tn"]
        + event_metrics["fp"]
        + event_metrics["fn"]
        == expected_event_count
    )


def test_template_frequency_detector_reuses_sequence_losses_for_event_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Template-frequency should score each event only once during prediction.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixture used to wrap the private
            scorer and count template-score lookups.
    """
    detector = _template_frequency_config(
        name="template_frequency",
        score_threshold=0.0,
    ).build_detector()
    with Progress(disable=True) as progress:
        detector.fit(
            [
                _sequence(
                    52,
                    templates=["normal login", "normal read"],
                    label=0,
                    split_label=SplitLabel.TRAIN,
                ),
            ],
            progress=progress,
        )

    sequence = _sequence(
        62,
        templates=["normal login", "panic failure", "normal read"],
        label=1,
        split_label=SplitLabel.TEST,
        event_labels=(0, 1, 0),
        evaluation_event_mask=(True, True, True),
    )
    call_count = 0
    original_score_template = inspect.getattr_static(
        detector,
        "_score_template",
    ).__get__(detector, type(detector))

    def counting_score_template(template: str) -> float:
        nonlocal call_count
        call_count += 1
        return original_score_template(template)

    monkeypatch.setattr(detector, "_score_template", counting_score_template)

    detector.predict(sequence)

    assert call_count == len(sequence.events)
    metrics = msgspec.to_builtins(detector.run_metrics(run_metrics={}))
    assert metrics["event_level_detection"]["events_seen"] == len(sequence.events)


def test_markov_detector_predictions_are_repeatable() -> None:
    """Repeated predictions from the transition detector should be identical."""
    detector = _markov_config(name="markov").build_detector()
    train_sequences = _supervised_train_sequences()
    with Progress(disable=True) as progress:
        detector.fit(train_sequences, progress=progress)
    normal_sequence = train_sequences[0]
    anomalous_sequence = _sequence(
        24,
        templates=["panic failure", "disk failure"],
        label=1,
        split_label=SplitLabel.TEST,
    )

    first = detector.predict(anomalous_sequence)
    second = detector.predict(anomalous_sequence)

    assert detector.threshold_source == "train_score_quantile"
    assert detector.predict(normal_sequence).predicted_label == 0
    assert first == second


def test_markov_detector_pure_test_predictions_skip_mask_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure test predictions should not rebuild the evaluation mask.

    Args:
        monkeypatch (pytest.MonkeyPatch): Test double used to ensure the
            evaluation mask helper is never called on a pure test sequence.
    """
    detector = _markov_config(name="markov").build_detector()
    train_sequences = _supervised_train_sequences()
    with Progress(disable=True) as progress:
        detector.fit(train_sequences, progress=progress)
    sequence = _sequence(
        25,
        templates=["panic failure", "disk failure"],
        label=1,
        split_label=SplitLabel.TEST,
    )

    def _should_not_be_called(_sequence: TemplateSequence) -> tuple[bool, ...]:
        msg = "mask helper should not be called for pure test sequences"
        raise AssertionError(msg)

    monkeypatch.setattr(
        markov_module,
        "evaluation_event_mask_for_sequence",
        _should_not_be_called,
    )

    first = detector.predict(sequence)
    second = detector.predict(sequence)

    assert first == second


def test_markov_detector_uses_event_masks_for_fit_and_scoring() -> None:
    """Markov should respect DeepLog-style masking without losing context."""
    detector = _markov_config(name="markov").build_detector()
    train_sequence = _sequence(
        42,
        templates=["A", "B", "C", "D"],
        label=0,
        split_label=SplitLabel.TRAIN,
        training_event_mask=(True, False, True, False),
    )
    test_sequence = _sequence(
        43,
        templates=["A", "B", "C", "D"],
        label=1,
        split_label=SplitLabel.TEST,
        evaluation_event_mask=(False, False, False, True),
    )

    with Progress(disable=True) as progress:
        detector.fit([train_sequence], progress=progress)

    assert detector.normal_sequence_count == 1
    assert detector.normal_transition_count == 1
    assert detector.context_counts == Counter({("B",): 1})
    assert detector.transition_counts_by_context == {("B",): Counter({"C": 1})}
    assert detector.score(test_sequence) == pytest.approx(math.log(4.0))


def test_markov_detector_accepts_mixed_training_chunks_with_eligible_targets() -> None:
    """Markov should fit BGL-style mixed training chunks via event masks."""
    detector = _markov_config(name="markov").build_detector()
    mixed_train_sequence = _sequence(
        42,
        templates=["A", "B", "C", "D"],
        label=1,
        split_label=SplitLabel.TRAIN,
        training_event_mask=(True, False, True, False),
    )

    with Progress(disable=True) as progress:
        detector.fit([mixed_train_sequence], progress=progress)

    assert detector.normal_sequence_count == 1
    assert detector.normal_transition_count == 1
    assert detector.context_counts == Counter({("B",): 1})
    assert detector.transition_counts_by_context == {("B",): Counter({"C": 1})}


def test_markov_detector_fit_builds_eligible_indexes_once_per_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Markov fit should reuse eligible target indexes instead of rescanning them.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixture used to count Markov module
            set construction calls.
    """
    detector = _markov_config(name="markov").build_detector()
    train_sequence = _sequence(
        44,
        templates=[f"template-{index % 5}" for index in range(200)],
        label=0,
        split_label=SplitLabel.TRAIN,
        training_event_mask=tuple(True for _ in range(200)),
    )
    call_count = 0

    def counting_set(values: Iterable[object] = ()) -> set[object]:
        nonlocal call_count
        call_count += 1
        return builtins.set(values)

    monkeypatch.setattr(markov_module, "set", counting_set, raising=False)

    with Progress(disable=True) as progress:
        detector.fit([train_sequence], progress=progress)

    assert call_count == 1


def test_markov_detector_reports_event_level_metrics() -> None:
    """Markov event metrics should count labelled events, not chunks."""
    detector = _markov_config(name="markov").build_detector()
    train_sequences = [
        _sequence(
            70,
            templates=["A", "B", "C"],
            label=0,
            split_label=SplitLabel.TRAIN,
            training_event_mask=(True, True, True),
        ),
        _sequence(
            71,
            templates=["B", "C", "D"],
            label=0,
            split_label=SplitLabel.TRAIN,
            training_event_mask=(True, True, True),
        ),
    ]
    test_sequences = [
        _sequence(
            80,
            templates=["A", "B", "panic failure"],
            label=1,
            split_label=SplitLabel.TEST,
            event_labels=(0, 0, 1),
            evaluation_event_mask=(True, True, True),
        ),
        _sequence(
            81,
            templates=["B", "C"],
            label=0,
            split_label=SplitLabel.TEST,
            event_labels=(0, 0),
            evaluation_event_mask=(True, True),
        ),
    ]

    with Progress(disable=True) as progress:
        detector.fit(train_sequences, progress=progress)
    for sequence in test_sequences:
        detector.predict(sequence)

    expected_event_count = sum(
        max(len(sequence.events) - detector.order, 0) for sequence in test_sequences
    )
    expected_anomalous_event_count = 1
    manifest = detector.model_manifest(
        sequence_summary=SequenceSummary(
            sequence_count=4,
            train_sequence_count=2,
            test_sequence_count=2,
            train_label_counts={0: 2},
            test_label_counts={0: 1, 1: 1},
        ),
    )
    metrics = msgspec.to_builtins(detector.run_metrics(run_metrics={}))
    event_metrics = metrics["event_level_detection"]

    assert manifest.event_score_threshold >= 0.0
    assert manifest.event_threshold_source == "train_event_score_quantile"
    assert event_metrics["events_seen"] == expected_event_count
    assert event_metrics["events_eligible"] == expected_event_count
    assert event_metrics["events_seen"] > len(test_sequences)
    assert event_metrics["anomalous_event_count"] == expected_anomalous_event_count
    assert (
        event_metrics["tp"]
        + event_metrics["tn"]
        + event_metrics["fp"]
        + event_metrics["fn"]
        == expected_event_count
    )


def test_markov_detector_predict_scores_labelled_sequence_in_one_transition_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Markov predictions should score and record event metrics in one pass.

    Args:
        monkeypatch (pytest.MonkeyPatch): Test double used to count transition
            iteration without changing detector behaviour.
    """
    detector = _markov_config(name="markov").build_detector()
    train_sequence = _sequence(
        90,
        templates=["A", "B", "C"],
        label=0,
        split_label=SplitLabel.TRAIN,
        training_event_mask=(True, True, True),
    )
    test_sequence = _sequence(
        91,
        templates=["A", "B", "panic failure"],
        label=1,
        split_label=SplitLabel.TEST,
        event_labels=(0, 0, 1),
        evaluation_event_mask=(True, True, True),
    )

    with Progress(disable=True) as progress:
        detector.fit([train_sequence], progress=progress)

    original_sequence_transitions = inspect.getattr_static(
        markov_module,
        "_sequence_transitions",
    )
    call_count = 0

    def counting_sequence_transitions(
        templates: list[str],
        order: int,
        *,
        prefix_templates: list[str] | None = None,
    ) -> Iterator[tuple[int, tuple[str, ...], str]]:
        nonlocal call_count
        for transition in original_sequence_transitions(
            templates,
            order,
            prefix_templates=prefix_templates,
        ):
            call_count += 1
            yield transition

    monkeypatch.setattr(
        markov_module,
        "_sequence_transitions",
        counting_sequence_transitions,
    )

    detector.predict(test_sequence)

    assert call_count == EXPECTED_MARKOV_LABELLED_TRANSITION_COUNT
    metrics = msgspec.to_builtins(detector.run_metrics(run_metrics={}))
    assert (
        metrics["event_level_detection"]["events_seen"]
        == EXPECTED_MARKOV_LABELLED_TRANSITION_COUNT
    )


def test_markov_detector_scores_labelled_pure_test_sequences_in_one_transition_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure test Markov predictions should reuse the labelled transition pass.

    Args:
        monkeypatch (pytest.MonkeyPatch): Test double used to count transition
            iteration without changing detector behaviour.
    """
    expected_event_count = EXPECTED_MARKOV_LABELLED_TRANSITION_COUNT
    detector = _markov_config(name="markov").build_detector()
    train_sequence = _sequence(
        92,
        templates=["A", "B", "C"],
        label=0,
        split_label=SplitLabel.TRAIN,
        training_event_mask=(True, True, True),
    )
    test_sequence = _sequence(
        93,
        templates=["A", "B", "panic failure"],
        label=1,
        split_label=SplitLabel.TEST,
        event_labels=(0, 0, 1),
    )

    with Progress(disable=True) as progress:
        detector.fit([train_sequence], progress=progress)

    original_sequence_transitions = inspect.getattr_static(
        markov_module,
        "_sequence_transitions",
    )
    call_count = 0

    def counting_sequence_transitions(
        templates: list[str],
        order: int,
        *,
        prefix_templates: list[str] | None = None,
    ) -> Iterator[tuple[int, tuple[str, ...], str]]:
        nonlocal call_count
        for transition in original_sequence_transitions(
            templates,
            order,
            prefix_templates=prefix_templates,
        ):
            call_count += 1
            yield transition

    monkeypatch.setattr(
        markov_module,
        "_sequence_transitions",
        counting_sequence_transitions,
    )

    detector.predict(test_sequence)

    assert call_count == expected_event_count
    metrics = msgspec.to_builtins(detector.run_metrics(run_metrics={}))
    assert metrics["event_level_detection"]["events_seen"] == (expected_event_count)


def test_markov_manifest_includes_shared_sequence_summary_fields() -> None:
    """Markov manifests should expose normal-only transition statistics."""
    detector = _markov_config(name="markov").build_detector()
    with Progress(disable=True) as progress:
        detector.fit(_supervised_train_sequences(), progress=progress)
    sequence_summary = SequenceSummary(
        sequence_count=4,
        train_sequence_count=3,
        test_sequence_count=1,
        train_label_counts={0: 2, 1: 1},
        test_label_counts={0: 1},
    )

    manifest: MarkovManifest = detector.model_manifest(
        sequence_summary=sequence_summary,
    )

    assert manifest.detector == "markov"
    assert manifest.order == 1
    assert manifest.score_threshold >= 0.0
    assert manifest.threshold_source == "train_score_quantile"
    assert manifest.event_score_threshold >= 0.0
    assert manifest.event_threshold_source == "train_event_score_quantile"
    assert manifest.normal_sequence_count == EXPECTED_MARKOV_NORMAL_SEQUENCE_COUNT
    assert manifest.normal_transition_count == EXPECTED_MARKOV_NORMAL_TRANSITION_COUNT
    assert manifest.normal_context_vocabulary == EXPECTED_MARKOV_CONTEXT_VOCABULARY
    assert manifest.normal_template_vocabulary == EXPECTED_MARKOV_TEMPLATE_VOCABULARY


@pytest.mark.allow_no_new_coverage
def test_naive_bayes_detector_predictions_are_repeatable() -> None:
    """Repeated predictions from the handwritten detector should be identical."""
    # This protects experiment-layer detector determinism, which sits outside
    # the configured `anomalog` coverage target.
    detector = _naive_bayes_config(name="naive_bayes").build_detector()
    with Progress(disable=True) as progress:
        detector.fit(_supervised_train_sequences(), progress=progress)
    sequence = _sequence(
        21,
        templates=["panic failure", "disk failure"],
        label=1,
        split_label=SplitLabel.TEST,
    )

    first = detector.predict(sequence)
    second = detector.predict(sequence)

    assert first == second


@pytest.mark.allow_no_new_coverage
def test_naive_bayes_manifest_includes_shared_sequence_summary_fields() -> None:
    """Detector manifests should be typed and include shared run summary counts."""
    # This protects experiment-layer manifest shaping outside the configured
    # `anomalog` coverage target.
    detector = _naive_bayes_config(name="naive_bayes").build_detector()
    with Progress(disable=True) as progress:
        detector.fit(_supervised_train_sequences(), progress=progress)
    sequence_summary = SequenceSummary(
        sequence_count=4,
        train_sequence_count=3,
        test_sequence_count=1,
        train_label_counts={0: 2, 1: 1},
        test_label_counts={0: 1},
    )

    manifest = detector.model_manifest(
        sequence_summary=sequence_summary,
    )

    assert manifest.detector == "naive_bayes"
    assert manifest.train_sequence_count == sequence_summary.train_sequence_count
    assert manifest.test_sequence_count == sequence_summary.test_sequence_count
    assert manifest.train_label_counts == sequence_summary.train_label_counts
    assert manifest.test_label_counts == sequence_summary.test_label_counts
