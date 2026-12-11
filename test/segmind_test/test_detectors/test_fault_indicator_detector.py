"""
Tests for the FaultIndicatorDetector: a fault indicator of a semantic annotation turning
true or false is segmented into a FaultStartEvent and a FaultEndEvent.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from giskardpy.motion_statechart.context import MotionStatechartContext
from typing_extensions import List

from segmind.datastructures.events import FaultEndEvent, FaultEvent, FaultStartEvent
from segmind.detectors.atomic_event_detectors_nodes import FaultIndicatorDetector
from segmind.detectors.base import SegmindContext
from segmind.episode_segmenter import EpisodeSegmenterExecutor
from segmind.statecharts.segmind_statechart import SegmindStatechart
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Generator,
    GeneratorRotor,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import Body

# %% generator fixture


@dataclass
class AnnotatedGenerator:
    """
    A world holding a generator and its rotor, both annotated.
    """

    world: World
    """
    The world the annotations belong to.
    """

    generator: Generator
    """
    The annotated generator housing.
    """

    rotor: GeneratorRotor
    """
    The annotated rotor inside the generator.
    """


@pytest.fixture
def annotated_generator() -> AnnotatedGenerator:
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName("root"))
        world.add_kinematic_structure_entity(root)
        generator_body = Body(name=PrefixedName("generator"))
        rotor_body = Body(name=PrefixedName("generator_rotor"))
        world.add_connection(FixedConnection(parent=root, child=generator_body))
        world.add_connection(FixedConnection(parent=generator_body, child=rotor_body))
        rotor = GeneratorRotor(body=rotor_body)
        generator = Generator(body=generator_body, rotor=rotor)
        world.add_semantic_annotation(rotor)
        world.add_semantic_annotation(generator)
    return AnnotatedGenerator(world, generator, rotor)


def _executor(
    world: World, detector: FaultIndicatorDetector
) -> EpisodeSegmenterExecutor:
    executor = EpisodeSegmenterExecutor(context=MotionStatechartContext(world=world))
    executor.compile(SegmindStatechart().build_statechart([detector]))
    return executor


def _fault_events(executor: EpisodeSegmenterExecutor) -> List[FaultEvent]:
    logger = executor.context.require_extension(SegmindContext).logger
    return [event for event in logger.get_events() if isinstance(event, FaultEvent)]


def _exceed_eccentricity_limit(rotor: GeneratorRotor) -> None:
    rotor.static_air_gap_eccentricity = 2 * rotor.maximum_eccentricity_percent / 100.0


# %% segmentation


def test_a_healthy_generator_logs_no_fault(annotated_generator):
    executor = _executor(annotated_generator.world, FaultIndicatorDetector())
    for _ in range(3):
        executor.tick()
    assert _fault_events(executor) == []


def test_a_fault_indicator_is_segmented_into_start_and_end(annotated_generator):
    rotor = annotated_generator.rotor
    executor = _executor(annotated_generator.world, FaultIndicatorDetector())
    executor.tick()
    _exceed_eccentricity_limit(rotor)
    executor.tick()
    executor.tick()
    rotor.static_air_gap_eccentricity = 0.0
    executor.tick()

    events = _fault_events(executor)
    assert [type(event) for event in events] == [FaultStartEvent, FaultEndEvent]
    assert all(
        event.fault == GeneratorRotor.has_excessive_eccentricity.fget.__name__
        for event in events
    )
    assert all(event.annotation_name == GeneratorRotor.__name__ for event in events)
    assert all(event.tracked_object is rotor.body for event in events)


def test_a_fault_that_comes_back_is_logged_again(annotated_generator):
    rotor = annotated_generator.rotor
    executor = _executor(annotated_generator.world, FaultIndicatorDetector())
    for exceeded in (True, False, True):
        if exceeded:
            _exceed_eccentricity_limit(rotor)
        else:
            rotor.static_air_gap_eccentricity = 0.0
        executor.tick()
    starts = [
        event for event in _fault_events(executor) if isinstance(event, FaultStartEvent)
    ]
    assert len(starts) == 2


# %% what is watched


def test_fault_flags_are_not_read(annotated_generator):
    executor = _executor(annotated_generator.world, FaultIndicatorDetector())
    annotated_generator.generator.has_carbon_brush_failure = True
    annotated_generator.rotor.is_imbalanced = True
    executor.tick()
    assert _fault_events(executor) == []


def test_the_tracked_object_limits_what_is_watched(annotated_generator):
    generator, rotor = annotated_generator.generator, annotated_generator.rotor
    executor = _executor(
        annotated_generator.world, FaultIndicatorDetector(tracked_object=rotor.body)
    )
    generator.stator_winding_temperature = 2 * generator.maximum_winding_temperature
    _exceed_eccentricity_limit(rotor)
    executor.tick()
    assert [
        (event.annotation_name, event.fault) for event in _fault_events(executor)
    ] == [
        (
            GeneratorRotor.__name__,
            GeneratorRotor.has_excessive_eccentricity.fget.__name__,
        )
    ]
