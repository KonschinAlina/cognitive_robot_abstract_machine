"""
Tests for the fault indicators of the wind turbine annotations: derived properties that
compare measured values that belong together and report when they no longer match.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.mixins import HasFaultIndicators
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Anemometer,
    Blade,
    Gearbox,
    Generator,
    GeneratorRotor,
    Hub,
    MainShaft,
    Nacelle,
    Tower,
)
from semantic_digital_twin.spatial_types.spatial_types import Vector3
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    RevoluteConnection,
)
from semantic_digital_twin.world_description.world_entity import Body

# %% turbine fixture


@dataclass
class Drivetrain:
    """
    The annotated parts of a wind turbine drivetrain whose fault indicators are tested.
    """

    hub: Hub
    """
    The hub with three pitched blades.
    """

    main_shaft: MainShaft
    """
    The slow shaft between hub and gearbox.
    """

    gearbox: Gearbox
    """
    The gearbox between main shaft and generator rotor.
    """

    generator: Generator
    """
    The generator with its rotor.
    """


@pytest.fixture
def drivetrain() -> Drivetrain:
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName("root"))
        world.add_kinematic_structure_entity(root)

        def fixed_body(name: str) -> Body:
            body = Body(name=PrefixedName(name))
            world.add_connection(FixedConnection(parent=root, child=body))
            return body

        hub_body = fixed_body("hub")
        blades = []
        for number in (1, 2, 3):
            blade_body = Body(name=PrefixedName(f"blade_{number}"))
            world.add_kinematic_structure_entity(blade_body)
            world.add_connection(
                RevoluteConnection.create_with_dofs(
                    world=world,
                    parent=hub_body,
                    child=blade_body,
                    name=PrefixedName(f"blade_{number}_joint"),
                    axis=Vector3.Z(reference_frame=hub_body),
                )
            )
            blades.append(Blade(body=blade_body))
        hub = Hub(body=hub_body, blades=blades)
        main_shaft = MainShaft(body=fixed_body("main_shaft"))
        rotor = GeneratorRotor(body=fixed_body("generator_rotor"))
        generator = Generator(body=fixed_body("generator"), rotor=rotor)
        gearbox = Gearbox(
            body=fixed_body("gearbox"), main_shaft=main_shaft, generator_rotor=rotor
        )
        for annotation in (*blades, hub, main_shaft, rotor, generator, gearbox):
            world.add_semantic_annotation(annotation)
    return Drivetrain(hub, main_shaft, gearbox, generator)


# %% blade pitch


def test_blades_at_the_same_pitch_deviate_by_nothing(drivetrain):
    for blade in drivetrain.hub.blades:
        blade.rotate(0.2)
    assert drivetrain.hub.largest_pitch_deviation == pytest.approx(0.0)
    assert not drivetrain.hub.has_pitch_deviation


def test_a_blade_pitched_away_from_the_others_is_a_pitch_deviation(drivetrain):
    hub = drivetrain.hub
    offset = 2 * hub.maximum_pitch_deviation
    first, *others = hub.blades
    for blade in others:
        blade.rotate(0.2)
    first.rotate(0.2 + offset)
    assert hub.largest_pitch_deviation == pytest.approx(offset)
    assert hub.has_pitch_deviation


def test_a_pitch_deviation_within_its_limit_is_no_fault(drivetrain):
    hub = drivetrain.hub
    first, *others = hub.blades
    for blade in others:
        blade.rotate(0.2)
    first.rotate(0.2 + hub.maximum_pitch_deviation / 2)
    assert not hub.has_pitch_deviation


# %% gearbox speed ratio


def test_speeds_in_the_gear_ratio_deviate_by_nothing(drivetrain):
    gearbox = drivetrain.gearbox
    drivetrain.main_shaft.rotational_speed = 1.2
    gearbox.generator_rotor.rotational_speed = 1.2 * gearbox.ratio
    assert gearbox.speed_ratio_deviation == pytest.approx(0.0)
    assert not gearbox.has_implausible_speed_ratio


def test_a_generator_speed_off_the_gear_ratio_is_implausible(drivetrain):
    gearbox = drivetrain.gearbox
    reading_gain = 1 - 2 * gearbox.maximum_speed_ratio_deviation
    drivetrain.main_shaft.rotational_speed = 1.2
    gearbox.generator_rotor.rotational_speed = 1.2 * gearbox.ratio * reading_gain
    assert gearbox.speed_ratio_deviation == pytest.approx(reading_gain - 1)
    assert gearbox.has_implausible_speed_ratio


def test_the_speed_ratio_of_a_standing_main_shaft_is_not_judged(drivetrain):
    gearbox = drivetrain.gearbox
    drivetrain.main_shaft.rotational_speed = gearbox.minimum_input_speed / 2
    gearbox.generator_rotor.rotational_speed = 50.0
    assert gearbox.speed_ratio_deviation is None
    assert not gearbox.has_implausible_speed_ratio


# %% generator power reading


def _load_generator(generator: Generator, load_fraction: float) -> float:
    """
    Sets torque and speed so that the generator delivers the given fraction of its rated
    power, and returns that power.
    """
    generator.rotor.rotational_speed = generator.rated_speed
    generator.torque = (
        load_fraction
        * generator.rated_power
        / (generator.rated_speed * generator.efficiency)
    )
    return load_fraction * generator.rated_power


def test_a_power_reading_matching_torque_and_speed_deviates_by_nothing(drivetrain):
    generator = drivetrain.generator
    generator.output_power = _load_generator(generator, 0.8)
    assert generator.expected_output_power == pytest.approx(generator.output_power)
    assert generator.power_deviation == pytest.approx(0.0)
    assert not generator.has_implausible_power_reading


def test_a_power_reading_off_torque_and_speed_is_implausible(drivetrain):
    generator = drivetrain.generator
    reading_gain = 1 + 2 * generator.maximum_power_deviation
    generator.output_power = _load_generator(generator, 0.8) * reading_gain
    assert generator.power_deviation == pytest.approx(reading_gain - 1)
    assert generator.has_implausible_power_reading


def test_the_power_reading_of_an_idle_generator_is_not_judged(drivetrain):
    generator = drivetrain.generator
    _load_generator(generator, generator.minimum_checked_load_fraction / 2)
    generator.output_power = generator.rated_power
    assert generator.power_deviation is None
    assert not generator.has_implausible_power_reading


# %% gear oil particles


def test_a_few_metal_particles_in_the_gear_oil_are_no_fault(drivetrain):
    drivetrain.gearbox.metal_particle_count = 3
    assert not drivetrain.gearbox.has_excessive_metal_particles


def test_many_metal_particles_in_the_gear_oil_are_a_fault(drivetrain):
    drivetrain.gearbox.metal_particle_count = 31
    assert drivetrain.gearbox.has_excessive_metal_particles


# %% anemometers


def test_two_anemometers_reading_alike_are_plausible():
    anemometer = Anemometer(wind_speed=8.7, redundant_wind_speed=8.6)
    assert not anemometer.has_implausible_wind_speed_reading


def test_a_single_anemometer_is_plausible():
    anemometer = Anemometer(wind_speed=8.7)
    assert not anemometer.has_implausible_wind_speed_reading


def test_a_broken_current_loop_reading_negative_is_implausible():
    anemometer = Anemometer(wind_speed=8.6, redundant_wind_speed=-15.0)
    assert anemometer.has_implausible_wind_speed_reading


def test_anemometers_disagreeing_by_more_than_the_limit_are_implausible():
    anemometer = Anemometer(wind_speed=8.6, redundant_wind_speed=4.0)
    assert anemometer.has_implausible_wind_speed_reading


# %% nacelle


def test_a_warm_nacelle_within_its_limit_is_no_fault():
    nacelle = Nacelle(interior_temperature=30.0)
    assert not nacelle.has_overheated_interior


def test_a_nacelle_hotter_than_its_limit_is_overheated():
    nacelle = Nacelle(interior_temperature=323.3)
    assert nacelle.has_overheated_interior


# %% tower


@pytest.fixture
def tower() -> Tower:
    world = World()
    with world.modify_world():
        base = Body(name=PrefixedName("tower_section_1"))
        world.add_kinematic_structure_entity(base)
        tower = Tower(root=base)
        world.add_semantic_annotation(tower)
    return tower


def test_a_calm_tower_does_not_oscillate(tower):
    tower.fore_aft_acceleration = 0.06
    tower.side_to_side_acceleration = 0.05
    assert not tower.has_excessive_oscillation


def test_a_tower_swaying_sideways_beyond_its_limit_oscillates(tower):
    tower.side_to_side_acceleration = 0.15
    assert tower.has_excessive_oscillation


def test_a_tower_reports_its_faults_on_its_root_body(tower):
    assert tower.body is tower.root


# %% fault indicator interface


@pytest.mark.parametrize(
    "annotation_type",
    [Anemometer, Hub, Nacelle, Gearbox, Generator, GeneratorRotor, Tower],
)
def test_fault_indicators_are_derived_properties(annotation_type):
    assert issubclass(annotation_type, HasFaultIndicators)
    assert all(
        isinstance(indicator, property)
        for indicator in annotation_type.fault_indicators()
    )
