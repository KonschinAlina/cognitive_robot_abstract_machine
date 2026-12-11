from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Optional, Self, Tuple, TYPE_CHECKING, Union

import math

import numpy as np
from typing_extensions import List

from krrood.ormatic.utils import classproperty
from krrood.symbolic_math import symbolic_math
from random_events.interval import closed
from random_events.product_algebra import SimpleEvent
from semantic_digital_twin.datastructures.alignment import AlignmentPair
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.datastructures.variables import SpatialVariables
from semantic_digital_twin.exceptions import (
    NoGraspGeometry,
    InvalidPlaneDimensions,
    InvalidHingeActiveAxis,
    MissingSemanticAnnotationError,
    MissingMovableJointError,
)
from semantic_digital_twin.reasoning.predicates import InsideOf
from semantic_digital_twin.semantic_annotations.part_whole import (
    IsPartWholeRelationship,
)
from semantic_digital_twin.semantic_annotations.mixins import (
    HasSupportingSurface,
    HasRootRegion,
    HasDrawers,
    HasDoors,
    HasHandle,
    HasHandles,
    HasCaseAsRootBody,
    HasMovableJoint,
    HasApertures,
    IsPerceivable,
    HasRootBody,
    IsStorageSpace,
    HasLegs,
    HasSink,
    HasShelfLayers,
    HasGraspCandidates,
    HasPinchableWall,
    HasRim,
    HasFaultIndicators,
)
from krrood.entity_query_language.factories import and_, or_
from krrood.entity_query_language.query.match import Match
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.grasping.surface_grasp import (
    SurfaceGrasp,
    any_surface_grasp,
    from_any_side,
)
from semantic_digital_twin.spatial_types import (
    Point3,
    HomogeneousTransformationMatrix,
    Vector3,
)
from semantic_digital_twin.spatial_types.spatial_types import Pose, RotationMatrix
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import (
    VolumetricBoundingBox,
    Scale,
    Color,
)
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
)
from semantic_digital_twin.world_description.world_entity import (
    SemanticAnnotation,
    Body,
)
from semantic_digital_twin.specifications.connections import ConnectionSpecification
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
    KinematicStructureEntitySpecification,
    RegionSpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)

if TYPE_CHECKING:
    from semantic_digital_twin.world import World

from semantic_digital_twin.semantic_annotations.assembly_state import AssemblyState
from enum import Enum

@dataclass(eq=False)
class Furniture(SemanticAnnotation, ABC):
    """
    A semantic annotation that represents a piece of furniture.
    """


@dataclass(eq=False)
class Handle(HasGraspCandidates):
    """
    A handle is a physical entity that can be grasped by a hand or a robotic gripper to
    open or close an object.
    """

    def default_grasp_candidates(self) -> List[GraspCandidate]:
        """
        :return: Grasps drawn uniformly from :meth:`surface_grasp_statement`.
        """
        return self.drawn_grasp_candidates()

    def surface_grasp_statement(
        self,
        require_lifting: bool = False,
        lowest_height: float = 0.1,
        highest_height: float = 0.9,
        shallowest_depth: float = 0.0,
        deepest_depth: float = 0.5,
    ) -> Match[SurfaceGrasp]:
        """
        :param require_lifting: Whether to ask only for grasps that lift the object.
        :param lowest_height: The lowest height to grasp the handle at, as a fraction
            of its bounding box from its bottom to its top.
        :param highest_height: The height to grasp the handle below, as such a
            fraction.
        :param shallowest_depth: The least depth to close the fingers at, as a fraction
            of the handle's thinnest extent.
        :param deepest_depth: The depth to close the fingers short of, as such a
            fraction.
        :return: The handle between the two heights, closing on it between the two
            depths.
        """
        thinnest_extent = float(min(self.grasp_surface().extents))
        grasp = any_surface_grasp(require_lifting)
        return grasp.where(
            grasp.height >= lowest_height,
            grasp.height < highest_height,
            grasp.depth >= shallowest_depth * thinnest_extent,
            grasp.depth < deepest_depth * thinnest_extent,
            *from_any_side(grasp),
        )

    @classmethod
    def _create_handle_geometry(
        cls, scale: Scale, thickness: float = 0.0
    ) -> SimpleEvent:
        """
        Create a box event representing the handle.

        :param scale: The scale of the handle.
        :param thickness: The thickness of the handle walls.
        """
        x_interval = closed(-scale.x + thickness, 0)
        y_interval = closed(-scale.y / 2, scale.y / 2)
        z_interval = closed(
            -scale.z / 2 + thickness,
            scale.z / 2 - thickness,
        )

        return SimpleEvent.from_data(
            {
                SpatialVariables.x.value: x_interval,
                SpatialVariables.y.value: y_interval,
                SpatialVariables.z.value: z_interval,
            }
        )

    @classmethod
    def get_default_root_kinematic_structure_entity_specification(
        cls,
        name: Optional[str] = None,
        scale: Optional[Scale] = None,
        connection_specification: Optional[ConnectionSpecification] = None,
        *,
        thickness: float = 0.005,
    ) -> BodySpecification:
        """
        Build the default handle body specification, matching the hollow handle geometry
        generated by :meth:`create_with_new_body_in_world`.

        :param name: The name of bodies created from the specification.
        :param scale: The scale of the handle. Defaults to ``Scale(0.05, 0.02, 0.1)``.
        :param thickness: The thickness of the handle walls.
        :param connection_specification: Connection attaching the entity to its parent.
            ``None`` defers to the annotation type's default at spawn time.
        :return: A body specification with the handle geometry.
        """
        scale = scale or Scale(0.05, 0.02, 0.1)
        handle_event = cls._create_handle_geometry(scale=scale).as_composite_set()
        inner_box = cls._create_handle_geometry(
            scale=scale, thickness=thickness
        ).as_composite_set()
        handle_event -= inner_box

        return BodySpecification.from_event(
            name, handle_event, connection_specification=connection_specification
        )


@dataclass(eq=False)
class Dishwasher(HasCaseAsRootBody, HasDoors, HasDrawers):
    """
    A dishwasher is a kitchen appliance used for cleaning dishes, utensils, and
    cookware.

    It typically has a front door that opens to reveal racks for loading dirty items and
    a control panel for selecting wash cycles.
    """

    @classproperty
    def _hole_direction_axis(cls) -> Vector3:
        return Vector3.NEGATIVE_X()


@dataclass(eq=False)
class Aperture(HasRootRegion):
    """
    An opening in a physical entity.

    An example is like a hole in a wall that can be used to enter a room.
    """

    @classmethod
    def create_with_new_region_in_world_from_body(
        cls,
        name: str,
        world: World,
        body: Body,
        parent_T_self: Optional[HomogeneousTransformationMatrix] = None,
    ) -> Self:
        world.update_forward_kinematics()
        body_scale = (
            body.collision.as_bounding_box_collection_in_frame(body)
            .bounding_box()
            .scale
        )
        return cls.create_with_new_region_in_world(
            name, world, parent_T_self, scale=body_scale
        )

    def _mount_strategy(
        self,
        main_has_root_body_annotation: HasRootBody,
        relationship: IsPartWholeRelationship,
    ) -> None:
        """
        Cut this aperture out of the whole's geometry when the relationship calls for
        it, then mount as a kinematic child.

        An aperture mounted into a field that does not remove geometry marks a passage
        rather than a hole, so the whole keeps its material.
        """
        if relationship.removes_part_geometry_from_whole:
            self._remove_aperture_geometry_from_parent(main_has_root_body_annotation)
        super()._mount_strategy(main_has_root_body_annotation, relationship)

    def _remove_aperture_geometry_from_parent(self, parent: HasRootBody):
        """
        Remove the geometry of the aperture from the parent body's collision and visual
        geometry.

        :param parent: The parent from which the aperture geometry is removed.
        """
        world = parent._world
        world.update_forward_kinematics()
        hole_event = self.root.area.as_bounding_box_collection_in_frame(
            parent.root
        ).event
        wall_event = parent.root.collision.as_bounding_box_collection_in_frame(
            parent.root
        ).event
        new_wall_event = wall_event - hole_event
        new_bounding_box_collection = BoundingBoxCollection.from_event(
            VolumetricBoundingBox, parent.root, new_wall_event
        ).as_shapes()

        parent.root.collision = new_bounding_box_collection
        parent.root.visual = new_bounding_box_collection

    @classmethod
    def get_default_root_kinematic_structure_entity_specification(
        cls,
        name: Optional[str] = None,
        scale: Optional[Scale] = None,
        connection_specification: Optional[ConnectionSpecification] = None,
    ) -> RegionSpecification:
        """
        Build the default region specification whose ``area`` geometry matches what
        :meth:`create_with_new_region_in_world` generates from ``scale``.

        :param name: The name of regions created from the specification.
        :param scale: The scale used to generate the region area geometry. Defaults to
            ``Scale()``.
        :param connection_specification: Connection attaching the entity to its parent.
            ``None`` defers to the annotation type's default at spawn time.
        :return: A region specification with a single box area derived from ``scale``.
        """
        scale = scale or Scale()
        return RegionSpecification.from_event(
            name,
            scale.to_simple_event().as_composite_set(),
            connection_specification=connection_specification,
        )


@dataclass(eq=False)
class EntryWay(Aperture):
    """
    The passage a door covers.

    It is coextensive with the door leaf, so mounting it on its door leaves the door's
    geometry intact; mounting it on a :class:`Wall` cuts the doorway out of the wall.
    """

    @classmethod
    def get_default_root_kinematic_structure_entity_specification(
        cls,
        name: Optional[str] = None,
        scale: Optional[Scale] = None,
        connection_specification: Optional[ConnectionSpecification] = None,
        *,
        color: Optional[Color] = None,
    ) -> RegionSpecification:
        """
        Build the default entry way region specification: a box coextensive with the
        door leaf, translucent so the passage is visible without occluding the door.

        :param name: The name of regions created from the specification.
        :param scale: The scale of the passage. Defaults to ``Scale()``.
        :param connection_specification: Connection attaching the entity to its parent.
            ``None`` defers to the annotation type's default at spawn time.
        :param color: The colour of the passage. Defaults to translucent white.
        :return: A region specification with the passage geometry.
        """
        return RegionSpecification.box(
            name,
            scale or Scale(),
            color=color or Color(R=1.0, G=1.0, B=1.0, A=0.2),
            connection_specification=connection_specification,
        )


@dataclass(eq=False)
class Door(HasHandle, HasMovableJoint):
    """
    A door is a physical entity that has covers an opening, has a movable body and a
    handle.
    """

    entry_way: Optional[EntryWay] = field(
        default=None, metadata=IsPartWholeRelationship().as_dict()
    )
    """
    The entry way of the door: the passage the door covers.

    It is coextensive with the door leaf, so mounting it leaves the door's geometry
    intact; mounting the same entry way on a :class:`Wall` cuts the doorway out of it.
    """

    @classproperty
    def default_scale(cls) -> Scale:
        """
        The scale the door's geometry and its entry way are built from when the caller
        supplies none.
        """
        return Scale(0.03, 1, 2)

    @classmethod
    def get_annotation_specification(
        cls,
        name: str,
        root_specification: KinematicStructureEntitySpecification,
        *,
        parent_connection_specification: Optional[ConnectionSpecification] = None,
        annotation_kwargs: Optional[dict] = None,
        part_specifications: Optional[dict] = None,
    ) -> SemanticAnnotationWithRootSpecification[Self]:
        """
        Extend the door specification with its entry way, declared as a nested part so a
        door always carries the passage it covers.

        The entry way is coextensive with the door leaf, so it is sized from the root
        specification's own geometry rather than from a separately supplied scale. A
        caller-supplied ``entry_way`` entry replaces the default one.

        :param name: The name of the annotation and its root entity.
        :param root_specification: The specification of the door's root body.
        :param parent_connection_specification: Connection attaching the root to its
            parent.
        :param annotation_kwargs: Inert keyword arguments for the annotation
            constructor.
        :param part_specifications: Nested annotation parts keyed by part-whole
            relationship field name.
        :return: The annotation specification.
        """
        entry_way_specification = EntryWay.get_annotation_specification(
            f"{name}_entry_way",
            EntryWay.get_default_root_kinematic_structure_entity_specification(
                scale=root_specification.scale
            ),
        )
        return super().get_annotation_specification(
            name,
            root_specification,
            parent_connection_specification=parent_connection_specification,
            annotation_kwargs=annotation_kwargs,
            part_specifications={
                "entry_way": entry_way_specification,
                **(part_specifications if part_specifications is not None else {}),
            },
        )

    @classmethod
    def get_default_root_kinematic_structure_entity_specification(
        cls,
        name: Optional[str] = None,
        scale: Optional[Scale] = None,
        connection_specification: Optional[ConnectionSpecification] = None,
    ) -> BodySpecification:
        """
        Build the default door body specification.

        The door geometry is the base solid box; the ``EntryWay`` is a nested part
        specification and is not part of the door's own geometry.

        :param name: The name of bodies created from the specification.
        :param scale: The scale of the door. ``scale.x`` must be the smallest dimension.
            Defaults to :attr:`default_scale`.
        :param connection_specification: Connection attaching the entity to its parent.
            ``None`` defers to the annotation type's default at spawn time.
        :return: A body specification with the door box geometry.
        """
        scale = scale or cls.default_scale
        if not (scale.x < scale.y and scale.x < scale.z):
            raise InvalidPlaneDimensions(scale, clazz=Door)
        return super().get_default_root_kinematic_structure_entity_specification(
            name, scale, connection_specification
        )

    def calculate_self_T_movable_joint(
        self, axis: Vector3
    ) -> HomogeneousTransformationMatrix:
        """
        Calculate where the door's hinge sits: on the edge opposite its handle.

        :param axis: The axis the door swings about, in the door frame, along one of the
            frame's axes in either direction.
        :return: The pose of the hinge in the door frame.
        """
        if self.handle is None:
            raise MissingSemanticAnnotationError(self.__class__, Handle)

        connection = self.handle.root.parent_connection
        door_P_handle = connection.origin_expression.position
        scale = self.root.collision.scale

        # The axis' sign only decides which way the door swings, not which edge it
        # swings about.
        match [abs(component) for component in axis.to_np().tolist()]:
            case [0, 1, 0, 0]:
                sign = (
                    symbolic_math.sign(-1 * door_P_handle.z)
                    if door_P_handle.z != 0
                    else 1
                )
                offset = sign * (scale.z / 2)
                door_T_hinge = HomogeneousTransformationMatrix.from_xyz_rpy(z=offset)

            case [0, 0, 1, 0]:
                sign = (
                    symbolic_math.sign(-1 * door_P_handle.y)
                    if door_P_handle.y != 0
                    else 1
                )
                offset = sign * (scale.y / 2)
                door_T_hinge = HomogeneousTransformationMatrix.from_xyz_rpy(y=offset)
            case [1, 0, 0, 0]:
                sign = (
                    symbolic_math.sign(-1 * door_P_handle.x)
                    if door_P_handle.x != 0
                    else 1
                )
                offset = sign * (scale.x / 2)
                door_T_hinge = HomogeneousTransformationMatrix.from_xyz_rpy(x=offset)

            case _:
                raise InvalidHingeActiveAxis(axis=axis)

        return door_T_hinge


@dataclass(eq=False)
class DoubleDoor(SemanticAnnotation):
    """
    A semantic annotation that represents a double door with left and right doors.
    """

    door_0: Door = field(kw_only=True)
    door_1: Door = field(kw_only=True)

    def calculate_left_right_door_from_view_point(
        self, world_T_view_point: HomogeneousTransformationMatrix
    ) -> Tuple[Door, Door]:
        """
        Calculate which door is the left and which is the right door based on a given
        view point.

        :param world_T_view_point: The transformation matrix of the view point.
        :return: A tuple containing the left and right door. the first door is the left
            door, the second door is the right door.
        """
        world_T_door_0 = self.door_0.root.global_transform
        view_point_T_door_0 = world_T_view_point.inverse() @ world_T_door_0
        world_T_door_1 = self.door_1.root.global_transform
        view_point_T_door_1 = world_T_view_point.inverse() @ world_T_door_1
        if view_point_T_door_0.y > view_point_T_door_1.y:
            return self.door_0, self.door_1
        else:
            return self.door_1, self.door_0


@dataclass(eq=False)
class Drawer(Furniture, HasCaseAsRootBody, HasHandle, HasMovableJoint):
    @classproperty
    def _hole_direction_axis(cls) -> Vector3:
        return Vector3.Z()

    def calculate_self_T_movable_joint(
        self, axis: Vector3
    ) -> HomogeneousTransformationMatrix:
        """
        A drawer slides, which moves it the same wherever its rails sit, so they sit at
        its origin.

        :param axis: The axis the drawer slides along, in the drawer frame.
        :return: The identity: the rails' frame is the drawer's frame.
        """
        return HomogeneousTransformationMatrix()

    @property
    def opening_ratio(self) -> float:
        """
        :return: How far this drawer stands pulled out, as a fraction of its travel.
        """
        if self.movable_joint is None:
            raise MissingMovableJointError(self)
        limits = self.movable_joint.dof.limits
        return (self.movable_joint.position - limits.lower.position) / (
            limits.upper.position - limits.lower.position
        )


@dataclass(eq=False)
class Elevator(HasCaseAsRootBody, HasDoors, HasMovableJoint):
    """
    An elevator in the world, consists of three walls a floor, double doors for entering and a prismatic drive that moves
    the elevator to other floors.
    """

    @classproperty
    def _hole_direction_axis(cls) -> Vector3:
        return Vector3.NEGATIVE_X()

    def calculate_self_T_movable_joint(
        self, axis: Vector3
    ) -> HomogeneousTransformationMatrix:
        """
        An elevator's drive slides it, which moves it the same wherever the drive sits,
        so it sits at the cabin's origin.

        :param axis: The axis the cabin travels along, in the cabin frame.
        :return: The identity: the drive's frame is the cabin's frame.
        """
        return HomogeneousTransformationMatrix()

    def open(self):
        """
        Opens the elevator doors
        """
        for door in self.doors:
            if door.movable_joint is None:
                raise MissingMovableJointError(door)
            door.movable_joint.position = door.movable_joint.dof.limits.upper.position

    def close(self):
        """
        Closes the elevator doors
        """
        for door in self.doors:
            if door.movable_joint is None:
                raise MissingMovableJointError(door)
            door.movable_joint.position = door.movable_joint.dof.limits.lower.position

    def drive_position_for_floor(self, floor: Level) -> float:
        """
        The drive position at which the elevator serves the given floor.

        The half height accounts for the case body's origin sitting at its ground rather
        than at its centre.

        :param floor: The floor the elevator should serve.
        :return: The position to drive the elevator's joint to.
        """
        return float(floor.floor_plane[0].z)

    def drive_to_floor(self, floor: Level):
        """
        Drives the elevator to the floor given
        """
        if self.movable_joint is None:
            raise MissingMovableJointError(self)
        self.movable_joint.position = self.drive_position_for_floor(floor)


############################### subclasses to Furniture


@dataclass(eq=False)
class ShelfLayer(HasSupportingSurface):
    """
    A horizontal surface used for storing objects, typically found inside cabinets or on
    walls.
    """

    _synonyms = {"level", "board"}


@dataclass(eq=False)
class Table(Furniture, HasSupportingSurface):
    """
    A semantic annotation that represents a table.
    """


@dataclass(eq=False)
class CounterTop(Furniture, HasSupportingSurface, HasSink):
    """
    A semantic annotation that represents a counter top.
    """

    _synonyms = {"countertop"}


@dataclass(eq=False)
class Cabinet(Furniture, HasCaseAsRootBody, HasDoors, HasDrawers):
    @classproperty
    def _hole_direction_axis(cls) -> Vector3:
        return Vector3.NEGATIVE_X()


@dataclass(eq=False)
class Fridge(Cabinet): ...


@dataclass(eq=False)
class Oven(HasRootBody, HasDoors): ...


@dataclass(eq=False)
class Dresser(Cabinet): ...


@dataclass(eq=False)
class Cupboard(Cabinet): ...


@dataclass(eq=False)
class Wardrobe(Cabinet): ...


@dataclass(eq=False)
class Floor(HasSupportingSurface):
    @classmethod
    def create_with_new_body_from_polytope_in_world(
        cls,
        name: str,
        world: World,
        floor_polytope: List[Point3],
        world_root_T_self: Optional[HomogeneousTransformationMatrix] = None,
    ) -> Self:
        """
        Create a Floor semantic annotation with a new body defined by the given list of
        Point3.

        :param name: The name of the floor body.
        :param floor_polytope: A list of 3D points defining the floor poly
        """
        return cls.get_annotation_specification(
            name,
            BodySpecification.from_3d_points(name, floor_polytope),
        ).spawn(world, parent_T_self=world_root_T_self)

    @classmethod
    def get_default_root_kinematic_structure_entity_specification(
        cls,
        name: Optional[str] = None,
        scale: Optional[Scale] = None,
        connection_specification: Optional[ConnectionSpecification] = None,
    ) -> BodySpecification:
        """
        Build the default floor body specification, matching the convex-hull polytope
        geometry generated by :meth:`create_with_new_body_in_world` (which derives
        points from the scale bounding box).

        :param name: The name of bodies created from the specification.
        :param scale: The scale defining the floor polytope. Defaults to ``Scale()``.
        :param connection_specification: Connection attaching the entity to its parent.
            ``None`` defers to the annotation type's default at spawn time.
        :return: A body specification with the floor polytope mesh.
        """
        scale = scale or Scale()
        return BodySpecification.from_3d_points(
            name,
            scale.to_bounding_box().get_points(),
            connection_specification=connection_specification,
        )


@dataclass(eq=False)
class Room(SemanticAnnotation):
    """
    A closed area with a specific purpose.
    """

    floor: Floor = field(kw_only=True)
    """
    The room's floor.
    """


@dataclass(eq=False)
class Kitchen(Room): ...


@dataclass(eq=False)
class Bedroom(Room): ...


@dataclass(eq=False)
class Bathroom(Room): ...


@dataclass(eq=False)
class LivingRoom(Room): ...


@dataclass(eq=False)
class Level(HasRootRegion):
    """
    A level of a building
    """

    @property
    def floor_plane(self) -> Tuple[Point3, Point3]:
        """
        The floor plane of a level, expressed as two points

        :return: The floor plane of the level
        """
        min_point_global = self._world.transform(
            self.root.area.min_point, self._world.root
        )
        max_point_global = self._world.transform(
            self.root.area.max_point, self._world.root
        )
        min_z = min_point_global.z
        return min_point_global, Point3(
            max_point_global.x,
            max_point_global.y,
            min_z,
            reference_frame=self._world.root,
        )


@dataclass(eq=False)
class GroundFloor(Level): ...


@dataclass(eq=False)
class FirstFloor(Level): ...


@dataclass(eq=False)
class SecondFloor(Level): ...


@dataclass(eq=False)
class Wall(HasApertures):
    """
    A wall is a physical entity that separates two spaces and can contain apertures.

    Doors are a computed property.
    """

    _synonyms = {"walls"}

    @property
    def doors(self) -> Iterable[Door]:
        return [
            door
            for door in self._world.get_semantic_annotations_by_type(Door)
            if door.entry_way
            and InsideOf(
                door.entry_way.root, self.root, minimum_containment_ratio=0.1
            )()
        ]

    @classmethod
    def _create_wall_event(cls, scale: Scale) -> SimpleEvent:
        """
        Return the collision shapes for the wall.

        A wall event is created based on the scale of the wall, and doors are removed
        from the wall event. The resulting bounding box collection is converted to
        shapes.
        """
        x_interval = closed(-scale.x / 2, scale.x / 2)
        y_interval = closed(-scale.y / 2, scale.y / 2)
        z_interval = closed(0, scale.z)

        return SimpleEvent.from_data(
            {
                SpatialVariables.x.value: x_interval,
                SpatialVariables.y.value: y_interval,
                SpatialVariables.z.value: z_interval,
            }
        )

    @classmethod
    def get_default_root_kinematic_structure_entity_specification(
        cls,
        name: Optional[str] = None,
        scale: Optional[Scale] = None,
        connection_specification: Optional[ConnectionSpecification] = None,
    ) -> BodySpecification:
        """
        Build the default wall body specification, matching the geometry generated by
        :meth:`create_with_new_body_in_world` (a box whose z runs ``0..scale.z``).

        :param name: The name of bodies created from the specification.
        :param scale: The scale of the wall. ``scale.x`` must be the smallest dimension.
            Defaults to ``Scale()``.
        :param connection_specification: Connection attaching the entity to its parent.
            ``None`` defers to the annotation type's default at spawn time.
        :return: A body specification with the wall box geometry.
        """
        scale = scale or Scale()
        if not (scale.x < scale.y and scale.x < scale.z):
            raise InvalidPlaneDimensions(scale, clazz=Wall)
        return BodySpecification.from_event(
            name,
            cls._create_wall_event(scale).as_composite_set(),
            connection_specification=connection_specification,
        )

    def bloated_bounding_box_collection(
        self,
        origin: HomogeneousTransformationMatrix,
        bloat_amount: float,
        obstacle_height_clearance: float = 0.01,
    ) -> BoundingBoxCollection[VolumetricBoundingBox, Point3]:
        """
        Bloat this wall's bounding boxes along their thinner dimension only -- the
        side that faces the room -- rather than symmetrically in x and y.

        :param origin: The origin to express the bounding boxes relative to.
        :param bloat_amount: The amount to bloat by.
        :param obstacle_height_clearance: The amount to bloat by in z, regardless of
            ``bloat_amount``.
        :return: The bloated bounding boxes.
        """
        return BoundingBoxCollection(
            [
                (
                    bounding_box.bloat(bloat_amount, 0, obstacle_height_clearance)
                    if bounding_box.width > bounding_box.depth
                    else bounding_box.bloat(0, bloat_amount, obstacle_height_clearance)
                )
                for bounding_box in self.as_bounding_box_collection_at_origin(origin)
            ],
            origin.reference_frame,
        )


@dataclass(eq=False)
class Container(HasGraspCandidates):
    """
    An object that holds contents and has an opening they go in and out through.
    """


@dataclass(eq=False)
class Cookware(HasGraspCandidates):
    """
    An object used to cook with.
    """


@dataclass(eq=False)
class Tableware(HasGraspCandidates):
    """
    An object a table is set with for a meal.
    """


@dataclass(eq=False)
class Bottle(Container):
    """
    Abstract class for bottles.
    """


@dataclass(eq=False)
class Statue(HasGraspCandidates): ...


@dataclass(eq=False)
class SoapBottle(Bottle):
    """
    A soap bottle.
    """


@dataclass(eq=False)
class WineBottle(Bottle):
    """
    A wine bottle.
    """


@dataclass(eq=False)
class MustardBottle(Bottle):
    """
    A mustard bottle.
    """


@dataclass(eq=False)
class DrinkingContainer(Container, Tableware): ...


@dataclass(eq=False)
class Cup(HasHandle, HasRim, DrinkingContainer, IsPerceivable):
    """
    A cup.
    """


@dataclass(eq=False)
class Mug(HasHandle, HasRim, DrinkingContainer):
    """
    A mug, held by its handle.
    """


@dataclass(eq=False)
class CookingContainer(Container, Cookware): ...


@dataclass(eq=False)
class Lid(Cookware): ...


@dataclass(eq=False)
class Pan(CookingContainer):
    """
    A pan.
    """


@dataclass(eq=False)
class PanLid(Lid):
    """
    A pan lid.
    """


@dataclass(eq=False)
class Pot(CookingContainer, HasHandles):
    """
    A pot.
    """


@dataclass(eq=False)
class PotLid(Lid):
    """
    A pot lid.
    """


@dataclass(eq=False)
class Plate(HasSupportingSurface, Tableware):
    """
    A plate.
    """


@dataclass(eq=False)
class Rim(HasPinchableWall):
    """
    The upper edge of an open container's wall, which a gripper pinches from above.
    """

    def default_grasp_candidates(self) -> List[GraspCandidate]:
        """
        :return: Grasps drawn uniformly from :meth:`surface_grasp_statement`.
        """
        return self.drawn_grasp_candidates()

    def surface_grasp_statement(
        self,
        require_lifting: bool = False,
        lowest_height: float = 0.25,
        highest_height: float = 0.75,
    ) -> Match[SurfaceGrasp]:
        """
        :param require_lifting: Whether to ask only for grasps that lift the container.
        :param lowest_height: The lowest height to pinch the rim at, as a fraction of
            its height.
        :param highest_height: The height to pinch the rim below, as such a fraction.
        :return: The rim between the two heights, pinched across its wall.
        :raises NoGraspGeometry: If the rim has no wall to measure.
        """
        return self.wall_grasp_statement(lowest_height, highest_height, require_lifting)


@dataclass(eq=False)
class Bowl(HasRim, HasSupportingSurface, Container, Tableware, IsPerceivable):
    """
    A bowl, grasped by pinching the wall of its rim: it offers nothing to grip at its
    own origin, which is inside it.
    """


# Food Items
@dataclass(eq=False)
class Food(HasGraspCandidates):
    """
    A Group class for Food.
    """


@dataclass(eq=False)
class TunaCan(Food):
    """
    A tuna can.
    """


@dataclass(eq=False)
class Bread(Food):
    """
    Bread.
    """

    _synonyms = {
        "bumpybread",
        "whitebread",
        "loafbread",
        "honeybread",
        "grainbread",
    }


@dataclass(eq=False)
class CheezeIt(Food, IsPerceivable):
    """
    Some type of cracker.
    """


@dataclass(eq=False)
class Pringles(Food):
    """
    Pringles chips.
    """


@dataclass(eq=False)
class GelatinBox(Food):
    """
    Gelatin box.
    """


@dataclass(eq=False)
class TomatoSoup(Food):
    """
    Tomato soup.
    """


@dataclass(eq=False)
class Candy(Food, IsPerceivable):
    """
    A candy.
    """

    ...


@dataclass(eq=False)
class Noodles(Food, IsPerceivable):
    """
    A container of noodles.
    """

    ...


@dataclass(eq=False)
class Cereal(Food, IsPerceivable):
    """
    A container of cereal.
    """

    ...


@dataclass(eq=False)
class Milk(Food, IsPerceivable):
    """
    A container of milk.
    """


@dataclass(eq=False)
class SaltContainer(Container, IsPerceivable):
    """
    A container of salt.
    """


@dataclass(eq=False)
class Produce(Food):
    """
    In American English, produce generally refers to fresh fruits and vegetables
    intended to be eaten by humans.
    """

    pass


@dataclass(eq=False)
class Fruit(Produce):
    """
    Fruit.
    """


@dataclass(eq=False)
class Vegetable(Produce):
    """
    Vegetable.
    """


@dataclass(eq=False)
class Tomato(Fruit):
    """
    A tomato.
    """


@dataclass(eq=False)
class Lettuce(Vegetable):
    """
    Lettuce.
    """


@dataclass(eq=False)
class Carrot(Vegetable):
    """
    A carrot.
    """


@dataclass(eq=False)
class Apple(Fruit):
    """
    An apple.
    """


@dataclass(eq=False)
class Banana(Fruit):
    """
    A banana.
    """


@dataclass(eq=False)
class Orange(Fruit):
    """
    An orange.
    """


@dataclass(eq=False)
class Salt(Food):
    """
    A pack or container of salt (e.g., salt shaker or salt can).
    """


@dataclass(eq=False)
class CoffeeTable(Table):
    """
    A coffee table.
    """


@dataclass(eq=False)
class DiningTable(Table, HasLegs):
    """
    A dining table.
    """


@dataclass(eq=False)
class SideTable(Table):
    """
    A side table.
    """

    _synonyms = {"bedside"}


@dataclass(eq=False)
class Desk(Table, HasLegs):
    """
    A desk.
    """


@dataclass(eq=False)
class Chair(Furniture):
    """
    Abstract class for chairs.
    """


@dataclass(eq=False)
class OfficeChair(Chair):
    """
    An office chair.
    """


@dataclass(eq=False)
class Armchair(Chair):
    """
    An armchair.
    """


@dataclass(eq=False)
class TrashCan(HasCaseAsRootBody, Furniture):
    """
    Abstract class for Trash Can.
    """

    @classproperty
    def _hole_direction_axis(cls) -> Vector3:
        return Vector3.Z()


@dataclass(eq=False)
class Shelf(Cabinet, HasShelfLayers):
    """
    A shelving unit whose storage surfaces are modelled as explicit shelf layers.

    Each layer is a separate :class:`ShelfLayer` annotation, so objects can be placed on
    and reasoned about per layer.
    """


@dataclass(eq=False)
class Bed(Furniture):
    """
    A bed.
    """


@dataclass(eq=False)
class Sofa(Furniture, HasSupportingSurface):
    """
    A sofa.
    """


@dataclass(eq=False)
class Sink(HasRootBody):
    """
    A sink.
    """


@dataclass(eq=False)
class Kettle(CookingContainer): ...


@dataclass(eq=False)
class Decor(HasRootBody): ...


@dataclass(eq=False)
class WallDecor(Decor):
    """
    Wall decorations.
    """


@dataclass(eq=False)
class Cloth(HasGraspCandidates): ...


@dataclass(eq=False)
class Poster(WallDecor):
    """
    A poster.
    """


@dataclass(eq=False)
class WallPanel(HasRootBody):
    """
    A wall panel.
    """


@dataclass(eq=False)
class Potato(Vegetable): ...


@dataclass(eq=False)
class GarbageBin(HasRootBody):
    """
    A garbage bin.
    """


@dataclass(eq=False)
class Drone(HasRootBody): ...


@dataclass(eq=False)
class ProcthorBox(HasRootBody): ...


@dataclass(eq=False)
class Houseplant(HasRootBody):
    """
    A houseplant.
    """


@dataclass(eq=False)
class SprayBottle(Bottle):
    """
    A spray bottle.
    """


@dataclass(eq=False)
class Vase(Container):
    """
    A vase.
    """


@dataclass(eq=False)
class Book(HasGraspCandidates):
    """
    A book.
    """

    book_front: Optional[BookFront] = None


@dataclass(eq=False)
class BookFront(HasRootBody): ...


@dataclass(eq=False)
class SaltPepperShaker(SaltContainer):
    """
    A salt and pepper shaker.
    """


@dataclass(eq=False)
class Cutlery(HasHandle, Tableware):
    """
    A piece of cutlery, lying flat, grasped from above and across its length.
    """

    def default_grasp_candidates(self) -> List[GraspCandidate]:
        """
        :return: The grasp from above that closes across the piece, which lies flat.
        :raises NoGraspGeometry: If the root body has no collision geometry to tell
            which way the piece lies.
        """
        if not self.root.has_collision():
            raise NoGraspGeometry(self)
        bounding_box = self.root.collision.as_bounding_box_collection_in_frame(
            self.root
        ).bounding_box()
        along_x = bounding_box.x_interval.upper - bounding_box.x_interval.lower
        along_y = bounding_box.y_interval.upper - bounding_box.y_interval.lower
        finger_axis = Vector3.NEGATIVE_Y() if along_x >= along_y else Vector3.X()
        return [
            GraspCandidate(
                self,
                Pose(
                    orientation=RotationMatrix.from_vectors(
                        x=Vector3.NEGATIVE_Z(), y=finger_axis
                    ).quaternion,
                    reference_frame=self.root,
                ),
            )
        ]

    def surface_grasp_statement(
        self,
        require_lifting: bool = False,
        lowest_height: float = 0.2,
        highest_height: float = 0.8,
        shallowest_depth: float = 0.2,
        deepest_depth: float = 0.6,
        azimuth_tolerance: float = np.pi / 16,
        largest_pitch: float = 0.6,
        largest_roll: float = np.pi / 8,
    ) -> Match[SurfaceGrasp]:
        """
        :param require_lifting: Whether to ask only for grasps that lift the object.
        :param lowest_height: The lowest height to grasp at, as a fraction of the grasp
            surface's bounding box from its bottom to its top.
        :param highest_height: The height to grasp below, as such a fraction.
        :param shallowest_depth: The least depth to close the fingers at, as a fraction
            of the piece's length.
        :param deepest_depth: The depth to close the fingers short of, as such a
            fraction.
        :param azimuth_tolerance: How far off its length axis the piece may be seen
            from, either way, in radians.
        :param largest_pitch: How far the approach may tilt off vertical, in radians.
        :param largest_roll: How far the fingers may turn off closing across the
            length, either way, in radians.
        :return: Seen along its length from either end, the stretch between the two
            depths, closing across it.
        :raises NoGraspGeometry: If the root body has no shape to measure.
        """
        lowest, highest = self.grasp_surface().bounds
        extents = highest - lowest
        length_axis = max(
            (Vector3.X().to_np()[:3], Vector3.Y().to_np()[:3]),
            key=lambda axis: np.dot(extents, axis),
        )
        length = float(np.dot(extents, length_axis))
        azimuth_of_length_axis = math.atan2(length_axis[1], length_axis[0])
        end_azimuths = (azimuth_of_length_axis, azimuth_of_length_axis + np.pi)
        grasp = any_surface_grasp(require_lifting)
        return grasp.where(
            grasp.height >= lowest_height,
            grasp.height < highest_height,
            grasp.depth >= shallowest_depth * length,
            grasp.depth < deepest_depth * length,
            or_(
                *(
                    and_(
                        grasp.azimuth >= end_azimuth - azimuth_tolerance,
                        grasp.azimuth < end_azimuth + azimuth_tolerance,
                    )
                    for end_azimuth in end_azimuths
                )
            ),
            grasp.pitch >= 0.0,
            grasp.pitch < largest_pitch,
            grasp.roll >= np.pi / 2 - largest_roll,
            grasp.roll < np.pi / 2 + largest_roll,
        )


@dataclass(eq=False)
class Fork(Cutlery):
    """
    A fork.
    """


@dataclass(eq=False)
class Knife(Cutlery):
    """
    A butter knife.
    """


@dataclass(eq=False)
class Spoon(Cutlery, IsPerceivable): ...


@dataclass(eq=False)
class Pencil(HasGraspCandidates):
    """
    A pencil.
    """


@dataclass(eq=False)
class Pen(HasGraspCandidates):
    """
    A pen.
    """


@dataclass(eq=False)
class ShapeSortingPiece(HasGraspCandidates):
    """
    A loose piece of a shape-sorting toy, which drops through the hole of its
    own outline.
    """

    grasp_height: float = field(kw_only=True)
    """
    How far above its bottom face the piece is gripped.

    Gripped low, the piece hangs as little as possible below the fingers when it is let
    go of over its hole; how low depends on how far the closing fingers reach past the
    point they are brought to.
    """

    def default_grasp_candidates(self) -> List[GraspCandidate]:
        """
        :return: The grasp from above, on the piece's vertical axis at
            :attr:`grasp_height`, closing along the piece's own x.
        :raises NoGraspGeometry: If the root body has no collision geometry to find the
            bottom face in.
        """
        if not self.root.has_collision():
            raise NoGraspGeometry(self)
        bottom_face = (
            self.root.collision.as_bounding_box_collection_in_frame(self.root)
            .bounding_box()
            .min_z
        )
        return [
            GraspCandidate(
                self,
                Pose(
                    position=Point3(
                        0.0,
                        0.0,
                        bottom_face + self.grasp_height,
                        reference_frame=self.root,
                    ),
                    orientation=RotationMatrix.from_vectors(
                        x=Vector3.NEGATIVE_Z(), y=Vector3.X()
                    ).quaternion,
                    reference_frame=self.root,
                ),
            )
        ]


@dataclass(eq=False)
class Baseball(HasGraspCandidates):
    """
    A baseball.
    """


@dataclass(eq=False)
class BottleCap(HasMovableJoint):
    """
    A cap that closes a bottle, typically mounted on a screw joint.
    """

    def calculate_self_T_movable_joint(
        self, axis: Vector3
    ) -> HomogeneousTransformationMatrix:
        """
        A cap screws about its own centre line, so its thread sits at its origin.

        :param axis: The thread axis, in the cap frame.
        :return: The identity: the thread's frame is the cap's frame.
        """
        return HomogeneousTransformationMatrix()


@dataclass(eq=False)
class Agent(HasRootBody):
    """
    Represents an entity in the world that can act, move, or be controlled.

    Agents are dynamic bodies with semantic meaning — they may have intent, behavior, or
    be controlled by external or internal logic. Examples include robots, humans, or
    other autonomous actors.
    """


@dataclass(eq=False)
class Human(Agent):
    """
    Represents a human agent in the environment.

    A Person is an Agent that is not robotically actuated and does not provide kinematic
    chains, end_effectors, or robot-specific components.

    This class exists primarily for semantic distinction, so that algorithms can treat
    human agents differently from robots if needed.
    """


@dataclass(eq=False)
class Parcel(HasGraspCandidates):
    """
    A parcel, as handled in a warehouse.
    """


@dataclass(eq=False)
class SemanticEnvironmentAnnotation(HasRootBody):
    """
    Represents a semantic annotation of the environment.
    """

    def obstacle_entities(
        self, search_space: BoundingBoxCollection[VolumetricBoundingBox, Point3]
    ) -> List[Body]:
        """
        Collect the obstacle bodies to consider within ``search_space``.

        Filters out robot bodies so a robot does not treat itself as an obstacle, and
        bodies without meaningful collision geometry.

        :param search_space: The search space; its reference frame is used to look up
            the owning world.
        :return: The obstacle bodies to consider.
        """
        world = search_space.reference_frame._world
        return [
            body
            for body in self.bodies_with_collision
            if body not in world.robot_bodies_with_collision
        ]

    def build_bloated_obstacle_collection(
        self,
        search_space: BoundingBoxCollection[VolumetricBoundingBox, Point3],
        semantic_wall_annotation: Optional[Wall] = None,
        bloat_obstacles: float = 0.0,
        bloat_walls: float = 0.0,
        obstacle_height_clearance: float = 0.01,
    ) -> BoundingBoxCollection[VolumetricBoundingBox, Point3]:
        """
        Collect and bloat this annotation's obstacle bounding boxes.

        Applies independent bloat amounts to obstacles and walls.

        :param search_space: The search space; its reference frame is used as the
            origin.
        :param semantic_wall_annotation: An optional wall annotation, bloated by its
            own rule (see :meth:`Wall.bloated_bounding_box_collection`).
        :param bloat_obstacles: Amount to expand each obstacle bounding box
            symmetrically in x and y.
        :param bloat_walls: Amount to expand wall bounding boxes in their thinner
            dimension.
        :param obstacle_height_clearance: Amount to expand every obstacle bounding box
            in z, regardless of ``bloat_obstacles``/``bloat_walls``.
        :return: A collection of the bloated obstacle and wall bounding boxes.
        """
        world_root = search_space.reference_frame
        origin = HomogeneousTransformationMatrix(reference_frame=world_root)

        entities_to_consider = self.obstacle_entities(search_space)

        collections = (
            entity.collision.as_bounding_box_collection_at_origin(origin)
            for entity in entities_to_consider
        )
        obstacle_bounding_boxes = BoundingBoxCollection.merge_all(
            collections, world_root
        )

        bloated_obstacles = BoundingBoxCollection(
            [
                bounding_box.bloat(
                    bloat_obstacles, bloat_obstacles, obstacle_height_clearance
                )
                for bounding_box in obstacle_bounding_boxes
            ],
            world_root,
        )

        if semantic_wall_annotation is not None:
            bloated_obstacles = bloated_obstacles.merge(
                semantic_wall_annotation.bloated_bounding_box_collection(
                    origin, bloat_walls, obstacle_height_clearance
                )
            )

        return bloated_obstacles


@dataclass(eq=False)
class RoomWithWallsAndDoors(Room):
    """
    A room with a type description (e.g., Ktichen) and walls and doors.
    """

    room_type: Optional[str] = field(kw_only=True, default=None)
    """
    Description of the type of the room in natural language.
    """

    walls: List[Wall] = field(kw_only=True, default_factory=list)
    """
    The walls enclosing this room.
    """

    doors: List[Door] = field(kw_only=True, default_factory=list)
    """
    The doors of the room.
    """


@dataclass(eq=False)
class DoorWithType(Door):
    """
    A Door that has a type description, e.g. "main entrance".
    """

    type_description: Optional[str] = field(kw_only=True, default=None)


@dataclass(eq=False)
class Leg(HasRootBody):
    """
    A leg that supports a piece of furniture.
    """


@dataclass(eq=False)
class Cooktop(HasRootBody):
    """
    A cooktop surface for cooking.
    """


@dataclass(eq=False)
class Tool(HasGraspCandidates, ABC):
    """
    A tool that is held by a robot's end effector to act on other bodies.
    """

    def _end_effector_name(self) -> PrefixedName:
        """
        :return: The name of the body that acts as the tool's tip, derived from the
            tool's root name.
        """
        root_name = self.root.name
        return PrefixedName(f"{root_name.name}_end_effector", root_name.prefix)

    def _find_end_effector_body(self) -> Optional[Body]:
        if self.root._world is None:
            return None

        end_effector_name = self._end_effector_name()
        for body in self.root._world.bodies:
            if (
                body.name == end_effector_name
                or body.name.name == end_effector_name.name
            ):
                return body
        return None

    def get_tool_frame(self) -> Body:
        """
        :return: The body acting as the tool's tip, or the tool's root if no dedicated
            tip body exists.
        """
        end_effector = self._find_end_effector_body()
        if end_effector is None:
            return self.root
        return end_effector

    @abstractmethod
    def tool_alignment(self, target: Union[Body, Pose]) -> List[AlignmentPair]:
        """
        :param target: The body or pose the tool acts on.
        :return: The normal pairs that must stay aligned while the tool acts on the
            target.
        """


@dataclass(eq=False)
class ToolWithHandle(Tool, HasHandle, ABC):
    """
    A tool held by its handle, acting through a tip body located ahead of its root.

    If the tip body does not exist yet, it is created and rigidly connected to the
    tool's root.
    """

    def __post_init__(self):
        super().__post_init__()
        if self.root._world is None:
            return
        if self._find_end_effector_body() is not None:
            return
        self._create_end_effector_body()

    def _create_end_effector_body(self):
        world = self.root._world
        tip_body = Body(name=self._end_effector_name())
        with world.modify_world():
            world.add_kinematic_structure_entity(tip_body)
            world.add_connection(
                FixedConnection(
                    parent=self.root,
                    child=tip_body,
                    parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                        x=0.1,
                        y=0.0,
                        z=0.0,
                        reference_frame=self.root,
                    ),
                )
            )


@dataclass(eq=False)
class Whisk(ToolWithHandle):
    """
    A whisk for mixing the contents of containers.
    """

    def tool_alignment(self, target: Union[Body, Pose]) -> List[AlignmentPair]:
        return [
            AlignmentPair(
                tip_normal=Vector3(-1, 0, 0, reference_frame=self.root),
                goal_normal=Vector3(0, 0, 1, reference_frame=target),
            )
        ]


@dataclass(eq=False)
class CuttingKnife(ToolWithHandle):
    """
    A knife for cutting food objects.
    """

    def tool_alignment(self, target: Union[Body, Pose]) -> List[AlignmentPair]:
        return [
            AlignmentPair(
                tip_normal=Vector3(1, 0, 0, reference_frame=self.root),
                goal_normal=Vector3(0, 1, 0, reference_frame=target),
            ),
            AlignmentPair(
                tip_normal=Vector3(0, 0, 1, reference_frame=self.root),
                goal_normal=Vector3(0, 0, 1, reference_frame=target),
            ),
        ]


@dataclass(eq=False)
class PouringCup(Tool, Container):
    """
    A cup for pouring liquids into containers.
    """

    def tool_alignment(self, target: Union[Body, Pose]) -> List[AlignmentPair]:
        return [
            AlignmentPair(
                tip_normal=Vector3(0, 0, 1, reference_frame=self.root),
                goal_normal=Vector3(0, 0, 1, reference_frame=target),
            )
        ]


@dataclass(eq=False)
class Sponge(Tool):
    """
    A sponge for wiping surfaces.

    .. note:: The sponge is grasped so its local Z axis points away from the gripper,
        which is why its alignments use negative Z normals unlike the other tools.
    """

    def tool_alignment(self, target: Union[Body, Pose]) -> List[AlignmentPair]:
        if isinstance(target, Body):
            return [
                AlignmentPair(
                    tip_normal=Vector3(0, 0, 1, reference_frame=self.root),
                    goal_normal=Vector3(0, 0, -1, reference_frame=target),
                )
            ]
        return [
            AlignmentPair(
                tip_normal=Vector3(0, 0, -1, reference_frame=self.root),
                goal_normal=self._pose_surface_normal(target),
            )
        ]

    def _pose_surface_normal(self, pose: Pose) -> Vector3:
        """
        :param pose: The pose whose surface normal is computed.
        :return: The pose's local Z axis expressed in the pose's reference frame.
        """
        reference_frame = (
            pose.reference_frame if pose.reference_frame is not None else self.root
        )
        rotation = pose.rotation_matrix.to_np()[:3, :3]
        return Vector3.from_iterable(
            rotation @ np.array([0.0, 0.0, 1.0]),
            reference_frame=reference_frame,
        )


@dataclass(eq=False)
class Microwave(IsStorageSpace, HasDoors):
    """
    A microwave oven, a kitchen appliance with a door that heats food placed inside it
    using microwave radiation.
    """


@dataclass(eq=False)
class Hood(HasRootBody):
    """
    A range hood mounted above a cooktop that vents cooking fumes.
    """


@dataclass(eq=False)
class Toaster(HasRootBody):
    """
    A countertop appliance for toasting slices of bread.
    """


@dataclass(eq=False)
class CoffeeMachine(HasRootBody):
    """
    A countertop appliance that brews coffee.
    """

    _synonyms = {"coffe"}

#########################################
########## wind turbine #################
#########################################

@dataclass(eq=False)
class TurbineSensor(SemanticAnnotation):
    """
    A device that detects a physical or chemical change in the environment.
    """

@dataclass(eq=False)
class Anemometer(SemanticAnnotation, HasFaultIndicators):
    """
    An instrument used to measure wind speed and air pressure.
    """

    # The anemometer body mounted on the nacelle roof
    body: Optional[Body] = None

    #### design parameters
    # Largest permissible difference between the readings of the two anemometers on the
    #   nacelle (in metres per second); healthy Senvion MM82 at Penmanshiel differ by
    #   0.1 m/s in the median and 2.4 m/s at most in 99.9 % of their 10-min means
    maximum_wind_speed_deviation: float = field(default=3.0, kw_only=True)

    #### live state
    # Current horizontal hub-height wind speed in metres per second
    wind_speed: float = field(default=0.0, kw_only=True)

    # Current reading of the second anemometer on the nacelle in metres per second, or
    #   None when the turbine has only one
    redundant_wind_speed: Optional[float] = field(default=None, kw_only=True)

    #### derived indicators
    @property
    def has_implausible_wind_speed_reading(self) -> bool:
        # returns whether a reading is negative (e.g. a broken 4-20 mA loop, which a
        #   Senvion MM82 reads as -15 m/s) or the two anemometers differ by more than
        #   `maximum_wind_speed_deviation`
        readings = [self.wind_speed]
        if self.redundant_wind_speed is not None:
            readings.append(self.redundant_wind_speed)
        return min(readings) < 0.0 or (
            max(readings) - min(readings) > self.maximum_wind_speed_deviation
        )

    @classmethod
    def fault_indicators(cls) -> tuple[property, ...]:
        return (cls.has_implausible_wind_speed_reading,)

@dataclass(eq=False)
class Blade(SemanticAnnotation):
    """
    An aerodynamic structure that is part of a wind turbine.
    Rotatable around its own axis by approx. 90 to 100 degrees (pitching)
    """

    # The blade shell, from the root bolted to the hub to the tip
    body: Optional[Body] = None

    # Whether the blade is bolted to the hub
    assembly_state: AssemblyState = field(
        default=AssemblyState.UNASSEMBLED, kw_only=True
    )

    #### design parameters
    # Distance from the blade root to the tip in metres.
    length: float = field(default=63.0, kw_only=True)

    # Smallest pitch angle the pitch drive can set (in radians)
    minimum_pitch_angle: float = field(default=-0.08726646259971647, kw_only=True)

    # Largest pitch angle the pitch drive can set (in radians)
    maximum_pitch_angle: float = field(default=1.6580627893946132, kw_only=True)

    # Pitch angle from which the blade is turned out of the wind (in radians)
    feathered_pitch_angle: float = field(default=math.pi / 2, kw_only=True)

    #### live state
    # Number of lightning strikes the tip receptor has registered
    lightning_strike_count: int = field(default=0, kw_only=True)

    # Current loss of power against the design power curve that is caused by this blade,
    #   as a fraction of the design power
    power_curve_deficit: float = field(default=0.0, kw_only=True)

    @property
    def pitch_angle(self) -> float | None:
        # returns the current pitch angle in radians, or ``None`` when the blade has no
        #   pitch joint
        pitch_joint = self.joint()
        if pitch_joint is None:
            return None
        return pitch_joint.position

    ### fault flags
    # Whether rain and particles have worn the gelcoat of the leading edge through to the
    #   laminate
    has_leading_edge_erosion: bool = field(default=False, kw_only=True)

    # Whether the bond line of the trailing edge has split open
    has_trailing_edge_crack: bool = field(default=False, kw_only=True)

    # Whether a lightning strike has burnt or delaminated the shell next to the tip receptor
    has_lightning_damage: bool = field(default=False, kw_only=True)

    ### derived indicators
    @property
    def is_feathered(self) -> bool:
        # returns whether the blade is turned out of the wind
        return (
            self.pitch_angle is not None
            and self.pitch_angle >= self.feathered_pitch_angle
        )

    @property
    def has_fault(self) -> bool:
        # return: Whether the blade has any damage
        return (
            self.has_leading_edge_erosion
            or self.has_trailing_edge_crack
            or self.has_lightning_damage
        )

    #### pitch joint
    def joint(self):
        # Get the parent connection (=joint) used for adjusting the blade pitch angle.
        if self.body is None:
            return None

        # Check the parent connection of the blade body
        if hasattr(self.body, "parent_connection") and self.body.parent_connection:
            conn_name = str(self.body.parent_connection.name).lower()

            # Checks if 'blade' or 'pitch' is in the joint name (e.g. blade_1_joint)
            if "blade" in conn_name or "pitch" in conn_name:
                return self.body.parent_connection
        return None

    def rotate(self, angle):
        # set the pitch angle for this blade (in radians)
        # 0.0 rad = normal operation
        # ~1.57 rad (90 deg) = feathering position
        j = self.joint()
        #print(j)
        if j is not None:
            j.position = angle
            if hasattr(self, "_world") and self._world:
                self._world.update_forward_kinematics()
        else:
            print(f"No pitch joint found for blade '{self.body.name}'!")

@dataclass(eq=False)
class Brake(SemanticAnnotation):
    """
    A mechanical device or system that slows down or stops motion using friction.
    """
    #class BrakeState(Enum):
    #    RELEASED = 1  # brake is open
    #    ENGAGING = 2  # brake is closing
    #    ENGAGED = 3   # brake is closed
    #    FAULT = 4     # error

    #### live state (the state FAULT doubles as a fault flag)
    #state: "BrakeState" = field(default=BrakeState.RELEASED, kw_only=True)

    #### derived indicators
    # returns true if brake is active
    #@property
    #def is_active(self):
    #    return self.state in (self.BrakeState.ENGAGING, self.BrakeState.ENGAGED)

    # returns the state of the brake
    #@property
    #def brake_state(self):
    #    return self.state

@dataclass(eq=False)
class BrakeDisc(Brake):
    """
    A circular metal plate (attached to a wind turbine's rotating shaft of to a wheel hub).
    """

@dataclass(eq=False)
class BrakeCaliper(Brake):
    """
    A mechanical clamp-like component ina brake system that houses the brake pads and hydraulic pistons.
    """

@dataclass(eq=False)
class Hub(SemanticAnnotation, HasFaultIndicators):
    """
    A central component of a wind turbine that connects the rotor blades to the main shaft.
    """

    #### structure and assembly
    # The hub casting the blades are bolted to
    body: Body | None = None

    # The blades bolted to the hub
    blades: list[Blade] = field(default_factory=list, kw_only=True)

    #### design parameters
    # Largest permissible difference between the pitch angle of one blade
    #   and the median pitch angle of all blades (in radians)
    maximum_pitch_deviation: float = field(
        default=math.radians(0.25), kw_only=True
    )

    #### derived indicators
    @property
    def largest_pitch_deviation(self) -> float | None:
        # returns the largest difference between the pitch angle of a blade and the median
        #   pitch angle of all blades, in radians, or ``None`` when a blade has no pitch joint
        pitch_angles = [blade.pitch_angle for blade in self.blades]
        if not pitch_angles or None in pitch_angles:
            return None
        median_pitch_angle = float(np.median(pitch_angles))
        return max(abs(angle - median_pitch_angle) for angle in pitch_angles)

    @property
    def has_pitch_deviation(self) -> bool:
        # returns whether a blade is pitched further from the others than
        #   `maximum_pitch_deviation` permits
        deviation = self.largest_pitch_deviation
        return deviation is not None and deviation > self.maximum_pitch_deviation

    @classmethod
    def fault_indicators(cls) -> tuple[property, ...]:
        return (cls.has_pitch_deviation,)

@dataclass(eq=False)
class Nacelle(SemanticAnnotation, HasFaultIndicators):
    """
    A weatherproof cover or housing located at the top of a wind turbine tower.
    """

    # The nacelle housing
    body: Optional[Body] = None

    #### design parameters
    # Highest permissible air temperature inside the nacelle (in degrees Celsius); at
    #   Penmanshiel 99.9 % of the 10-min maxima stay below 33 °C
    maximum_interior_temperature: float = field(default=45.0, kw_only=True)

    #### live state
    # Current air temperature inside the nacelle (in degrees Celsius)
    interior_temperature: float = field(default=20.0, kw_only=True)

    #### derived indicators
    @property
    def has_overheated_interior(self) -> bool:
        # returns whether the air inside the nacelle is hotter than permitted
        return self.interior_temperature > self.maximum_interior_temperature

    @classmethod
    def fault_indicators(cls) -> tuple[property, ...]:
        return (cls.has_overheated_interior,)

@dataclass(eq=False)
class Gearbox(SemanticAnnotation, HasFaultIndicators):
    """
    A mechanical device that converts the slow, high-torque rotation of the
    turbine's rotor blades into a fast, low-torque rotation.
    """

    #### structure and assembly
    # The gearbox housing on the drivetrain
    body: Body | None = None

    # The slow shaft that drives the gearbox
    main_shaft: MainShaft | None = field(default=None, kw_only=True)

    # The generator rotor the gearbox drives through the fast shaft
    generator_rotor: GeneratorRotor | None = field(default=None, kw_only=True)

    #### design parameters
    # Speed of the generator rotor divided by the speed of the main shaft
    # (NREL 5-MW reference turbine)
    ratio: float = field(default=97.0, kw_only=True)

    # Largest permissible relative difference between the measured speed ratio and `ratio`
    maximum_speed_ratio_deviation: float = field(default=0.02, kw_only=True)

    # Lowest main shaft speed at which the speed ratio is judged (in radians/s)
    minimum_input_speed: float = field(default=0.3, kw_only=True)

    # Largest permissible number of metal particles the oil debris sensor counts in the
    #   gear oil within 10 minutes. At Penmanshiel 99.9 % of the healthy counts are 3 or
    #    fewer, while the turbines' own particle alarms came with 31 to 100.
    maximum_metal_particle_count: int = field(default=10, kw_only=True)


    #### live state
    # Number of metal particles the oil debris sensor counted in the gear oil within the
    #     last 10 minutes; worn gears and bearings shed them
    metal_particle_count: int = field(default=0, kw_only=True)


    #### derived indicators
    @property
    def speed_ratio_deviation(self) -> float | None:

        # returns the relative difference between the measured speed ratio and `ratio`,
        # or ``None`` when a shaft is missing
        # or the main shaft turns slower than :attr:`minimum_input_speed`

        if self.main_shaft is None or self.generator_rotor is None:
            return None
        input_speed = self.main_shaft.rotational_speed
        if abs(input_speed) < self.minimum_input_speed:
            return None
        return self.generator_rotor.rotational_speed / (input_speed * self.ratio) - 1.0

    @property
    def has_implausible_speed_ratio(self) -> bool:

        # returns whether the measured speeds of main shaft and generator rotor differ from
        # `ratio` by more than :attr:`maximum_speed_ratio_deviation`
        deviation = self.speed_ratio_deviation
        return (
            deviation is not None
            and abs(deviation) > self.maximum_speed_ratio_deviation
        )

    @property
    def has_excessive_metal_particles(self) -> bool:
        # returns whether the gear oil carries more metal particles
        # than `maximum_metal_particle_count` permits
        return self.metal_particle_count > self.maximum_metal_particle_count

    @classmethod
    def fault_indicators(cls) -> tuple[property, ...]:
        return (cls.has_implausible_speed_ratio, cls.has_excessive_metal_particles)

@dataclass(eq=False)
class Filter(SemanticAnnotation):
    """
    A device used to remove contaminants from air or fluids/oil.
    """

@dataclass(eq=False)
class Generator(SemanticAnnotation, HasFaultIndicators):
    """
    A device that converts the mechanical rotation of the fast shaft into electrical
    energy.
    """

    # The generator housing on the drivetrain.
    body: Body | None = None

    # Whether the generator is mounted on the bedplate.
    assembly_state: AssemblyState = field(
        default=AssemblyState.UNASSEMBLED, kw_only=True)

    # The rotor turning inside the generator.
    rotor: GeneratorRotor | None = field(default=None, kw_only=True)

    """
    design parameters: nominal ratings (depend on the turbine type)
    """
    # Electrical power the generator delivers at full load (in watts)
    rated_power: float = field(default=5.0e6, kw_only=True) # OpenFast NREL 5MW default
    #rated_power: float = field(default=3.4e6, kw_only=True)

    # Line-to-line voltage at the stator terminals at full load (in volts)
    rated_voltage: float = field(default=690.0, kw_only=True)

    # Mechanical speed of the generator shaft at full load (in radians/s)
    rated_speed: float = field(default=122.91, kw_only=True)

    # Electrical output power divided by the mechanical input power
    #   (NREL 5-MW reference turbine)
    efficiency: float = field(default=0.944, kw_only=True)

    """
    design parameters: permissible operating limits
    """
    # Highest temperature the stator winding insulation permits (in degrees Celsius)
    maximum_winding_temperature: float = field(default=155.0, kw_only=True)

    # Highest permissible temperature of the generator bearings (in degrees Celsius)
    maximum_bearing_temperature: float = field(default=95.0, kw_only=True)

    # Highest permissible root-mean-square vibration velocity of the housing (in m/s)
    maximum_vibration_velocity: float = field(default=0.0045, kw_only=True)

    # Lowest expected output power fraction under rated wind conditions
    #   before a power loss fault is assumed
    minimum_expected_load_fraction: float = field(default=0.8, kw_only=True)

    # Largest permissible relative difference between :attr:`output_power` and
    #  `expected_output_power`
    maximum_power_deviation: float = field(default=0.06, kw_only=True)

    # Lowest `expected_output_power`, as a fraction of `rated_power`, at which
    #   the power reading is judged
    minimum_checked_load_fraction: float = field(default=0.1, kw_only=True)


    """
    live state (updated from OpenFAST and sensors)
    """
    # Whether the generator is taken out of operation for maintenance.
    is_under_maintenance: bool = field(default=False, kw_only=True)

    # Electrical power the generator currently delivers (in watts)
    # (OpenFast: GenPwr * 1000)
    output_power: float = field(default=0.0, kw_only=True)

    # Electromagnetic reaction torque currently applied by the generator (in newton metres Nm)
    # (OpenFast: GenTq * 1000)
    torque: float = field(default=0.0, kw_only=True)

    # Current temperature of the stator winding (in degrees Celsius)
    stator_winding_temperature: float = field(default=20.0, kw_only=True)

    # Current temperature of the bearing on the gearbox side (in degrees Celsius)
    drive_end_bearing_temperature: float = field(default=20.0, kw_only=True)

    # Current temperature of the bearing on the slip-ring side (in degrees Celsius)
    non_drive_end_bearing_temperature: float = field(default=20.0, kw_only=True)

    # Current root-mean-square vibration velocity of the housing (in m/s)
    vibration_velocity: float = field(default=0.0, kw_only=True)

    # Current temperature inside the terminal box (in degrees Celsius)
    terminal_box_temperature: float = field(default=20.0, kw_only=True)

    # Current fill level of the bearing lubrication, as a fraction of the full level
    lubricating_oil_level: float = field(default=1.0, kw_only=True)

    # Current radial offset between the axes of the fast shaft and the generator shaft (in metres)
    misalignment: float = field(default=0.0, kw_only=True)

    """
    fault flags (Liu et al. 2022)
    """
    # Whether a coil of the stator winding has failed.
    has_coil_failure: bool = field(default=False, kw_only=True)

    # Whether the electrical insulation of the copper winding in the stator is damaged
    has_winding_insulation_failure: bool = field(default=False, kw_only=True)

    # Whether the generator runs outside its permitted speed range
    has_speed_failure: bool = field(default=False, kw_only=True)

    # Whether the cooling fan has failed, so the generator heats up quickly under load
    has_fan_failure: bool = field(default=False, kw_only=True)

    # Whether the standstill heater has failed, so the generator
    #   is not kept warm in standby and refuses a cold start at low temperatures
    has_heater_failure: bool = field(default=False, kw_only=True)

    # Whether the generator encoder delivers no or an implausible speed signal
    has_encoder_failure: bool = field(default=False, kw_only=True)

    # Whether a carbon brush is worn out or has lost contact with its slip ring
    has_carbon_brush_failure: bool = field(default=False, kw_only=True)

    # Whether the electrical contact between the slip rings and the carbon brushes
    #   is interrupted or disturbed
    has_collector_ring_failure: bool = field(default=False, kw_only=True)

    # Whether the rotor brake pressure switch reports a wrong brake state
    has_rotor_pressure_switch_failure: bool = field(default=False, kw_only=True)


    """
    derived indicators
    """
    @property
    def load_fraction(self) -> float:
        # returns the current output power (as a fraction of `rated_power`)
        return self.output_power / self.rated_power

    @property
    def is_misaligned(self) -> bool:
        # returns whether the generator shaft is offset from the fast shaft
        return self.misalignment > 0.0

    @property
    def has_low_lubricating_oil_level(self) -> bool:
        # returns whether the bearing lubrication is below its full level
        return self.lubricating_oil_level < 1.0

    @property
    def has_overheated_winding(self) -> bool:
        # returns whether the stator winding is hotter than its insulation permits
        return self.stator_winding_temperature > self.maximum_winding_temperature

    @property
    def has_overheated_bearing(self) -> bool:
        # returns whether either generator bearing is hotter than permitted
        return (
                max(
                    self.drive_end_bearing_temperature,
                    self.non_drive_end_bearing_temperature,)
                > self.maximum_bearing_temperature)

    @property
    def is_vibrating_excessively(self) -> bool:
        # returns whether the housing vibrates more than permitted
        return self.vibration_velocity > self.maximum_vibration_velocity

    @property
    def expected_output_power(self) -> float | None:
        # returns the electrical power in watts that `torque` and the rotor's speed
        #  deliver at `efficiency`, or ``None`` without a rotor.

        if self.rotor is None:
            return None
        return self.torque * self.rotor.rotational_speed * self.efficiency

    @property
    def power_deviation(self) -> float | None:
        # returns the relative difference between :attr:`output_power` and
        #   `expected_output_power`, or ``None`` while the expected power is below
        #   `minimum_checked_load_fraction` of `rated_power`

        expected_power = self.expected_output_power
        if (
            expected_power is None
            or expected_power < self.minimum_checked_load_fraction * self.rated_power
        ):
            return None
        return self.output_power / expected_power - 1.0

    @property
    def has_implausible_power_reading(self) -> bool:
        # returns whether `output_power` differs from `expected_output_power`
        #   by more than `maximum_power_deviation`

        deviation = self.power_deviation
        return deviation is not None and abs(deviation) > self.maximum_power_deviation

    @classmethod
    def fault_indicators(cls) -> tuple[property, ...]:
        return (
            cls.is_misaligned,
            cls.has_low_lubricating_oil_level,
            cls.has_overheated_winding,
            cls.has_overheated_bearing,
            cls.is_vibrating_excessively,
            cls.has_implausible_power_reading,
        )

    @property
    def has_fault(self) -> bool:
        # returns whether the generator or its rotor has any fault or exceeds a limit.
        rotor_has_fault = self.rotor is not None and self.rotor.has_fault

        return (
            rotor_has_fault
            or self.is_misaligned
            or self.has_low_lubricating_oil_level
            or self.has_overheated_winding
            or self.has_overheated_bearing
            or self.is_vibrating_excessively
            or self.has_coil_failure
            or self.has_winding_insulation_failure
            or self.has_speed_failure
            or self.has_fan_failure
            or self.has_heater_failure
            or self.has_encoder_failure
            or self.has_carbon_brush_failure
            or self.has_collector_ring_failure
            or self.has_rotor_pressure_switch_failure
        )


@dataclass(eq=False)
class GeneratorRotor(SemanticAnnotation, HasFaultIndicators):
    """
    The rotating part of a generator, whose turning magnetic field induces the voltage
    in the stator windings.
    """

    #### structure and assembly
    # The rotor core on the generator shaft.
    body: Body | None = None

    # Whether the rotor is mounted in the generator.
    assembly_state: AssemblyState = field(
        default=AssemblyState.UNASSEMBLED, kw_only=True
    )

    """
    design parameters
    """
    # Whether permanent magnets produce the rotor's magnetic field, instead of windings
    #   fed through slip rings and carbon brushes
    has_permanent_magnets: bool = field(default=False, kw_only=True)

    # Number of magnetic north-south pole pairs around the rotor
    pole_pair_count: int = field(default=2, kw_only=True)

    # Number of electrical phases of the rotor winding
    phase_count: int = field(default=3, kw_only=True)

    # Number of coils of the rotor winding
    coil_count: int = field(default=6, kw_only=True)

    # Highest temperature the winding insulation permit (in degrees Celsius)
    maximum_winding_temperature: float = field(default=155.0, kw_only=True)

    # Highest permissible root-mean-square vibration velocity of the housing, (in m/s)
    maximum_vibration_velocity: float = field(default=0.0045, kw_only=True)

    # Highest permissible air-gap eccentricity between rotor and stator (in percent)
    maximum_eccentricity_percent: float = field(default=15.0, kw_only=True)

    # Frequency of the electrical grid the generator feeds (in hertz)
    grid_frequency: float = field(default=50.0, kw_only=True)

    # Design width of the radial air gap between rotor and stator when centred (in millimetres)
    nominal_air_gap_mm: float = field(default=2.0, kw_only=True)

    """
    live state
    """
    # Current mechanical speed of the rotor in radians per second
    rotational_speed: float = field(default=0.0, kw_only=True)

    # Current temperature of the rotor winding (in degrees Celsius)
    winding_temperature: float = field(default=20.0, kw_only=True)

    # Current root-mean-square vibration velocity of the rotor (in m/s)
    vibration_velocity: float = field(default=0.0, kw_only=True)

    # Current minimum radial width of the air gap between rotor and stator under load (in millimetres)
    current_air_gap_mm: float = field(default=2.0, kw_only=True)

    # Offset of the rotor's axis from the stator's axis that stays at the same place on
    #   the stator, as a fraction of the even air gap's width
    static_air_gap_eccentricity: float = field(default=0.0, kw_only=True)

    # Offset of the rotor's center from its axis of rotation, which turns with the rotor,
    #   as a fraction of the even air gap's width
    dynamic_air_gap_eccentricity: float = field(default=0.0, kw_only=True)

    """
    fault flags
    """
    # Whether damaged insulation lets current pass between turns of a rotor winding.
    has_winding_short_circuit: bool = field(default=False, kw_only=True)

    # Whether a rotor winding or its connection is interrupted.
    has_winding_open_circuit: bool = field(default=False, kw_only=True)

    # Whether damaged insulation lets current pass from a rotor winding to the rotor core.
    has_winding_ground_fault: bool = field(default=False, kw_only=True)

    # Whether the rotor's mass is unevenly distributed around its axis.
    is_imbalanced: bool = field(default=False, kw_only=True)

    # Whether the rotor touches the stator while turning.
    rubs_stator: bool = field(default=False, kw_only=True)

    # Whether permanent magnets of the rotor have lost field strength.
    is_demagnetised: bool = field(default=False, kw_only=True)

    """
    derived indicators
    """
    @property
    def eccentricity_percent(self) -> float:
        # Total air-gap eccentricity in percent (from air gap width or static/dynamic offsets)
        gap_ecc = 0.0
        if self.nominal_air_gap_mm > 0.0:
            gap_ecc = (
                    abs(self.nominal_air_gap_mm - self.current_air_gap_mm) / self.nominal_air_gap_mm * 100.0
            )
        offset_ecc = (self.static_air_gap_eccentricity + self.dynamic_air_gap_eccentricity) * 100.0
        return max(gap_ecc, offset_ecc)

    @property
    def has_excessive_eccentricity(self) -> bool:
        # returns whether the air-gap eccentricity exceeds `maximum_eccentricity_percent`
        return self.eccentricity_percent > self.maximum_eccentricity_percent

    @property
    def is_vibrating_excessively(self) -> bool:
        # returns whether the housing vibrates more than permitted
        return self.vibration_velocity > self.maximum_vibration_velocity

    @property
    def synchronous_speed(self) -> float:
        # returns the mechanical speed in radians per second at which the rotor turns
        #   in step with the grid
        return 2 * math.pi * self.grid_frequency / self.pole_pair_count

    @property
    def slip(self) -> float:
        # returns the fraction by which the rotor turns slower than`synchronous_speed`;
        #   negative when it turns faster
        return (self.synchronous_speed - self.rotational_speed) / self.synchronous_speed

    @property
    def is_overheated(self) -> bool:
        # returns whether the winding is hotter than its insulation permits
        return self.winding_temperature > self.maximum_winding_temperature

    @classmethod
    def fault_indicators(cls) -> tuple[property, ...]:
        return (
            cls.has_excessive_eccentricity,
            cls.is_vibrating_excessively,
            cls.is_overheated,
        )

    @property
    def has_fault(self) -> bool:
        # returns whether the rotor has any fault or exceeds a limit
        return (
                self.is_overheated
                or self.has_winding_short_circuit
                or self.has_winding_open_circuit
                or self.has_winding_ground_fault
                or self.is_imbalanced
                or self.rubs_stator
                or self.is_demagnetised
                or self.has_excessive_eccentricity
                or self.is_vibrating_excessively
        )

@dataclass(eq=False)
class Tower(HasRootBody, HasDoors, HasFaultIndicators):
    """
    A tall, vertical structure that supports the nacelle and the rotor blades of a wind
    turbine.
    """

    # Whether the tower is erected on its foundation
    assembly_state: AssemblyState = field(
        default=AssemblyState.UNASSEMBLED, kw_only=True
    )

    """
    design parameters
    """
    # Distance from the base flange to the top flange (in metres)
    height: float = field(default=108.0, kw_only=True)

    # Number of steel sections bolted on top of each other
    section_count: int = field(default=4, kw_only=True)

    # Outer diameter of the tower shell at the base flange (in metres)
    base_outer_diameter: float = field(default=5.99, kw_only=True)

    # Outer diameter of the tower shell at the top flange (in metres)
    top_outer_diameter: float = field(default=3.0, kw_only=True)

    # Thickness of the steel shell at the base flange (in metres)
    base_wall_thickness: float = field(default=0.05697, kw_only=True)

    # Thickness of the steel shell at the top flange (in metres)
    top_wall_thickness: float = field(default=0.02674, kw_only=True)

    # Highest permissible fore-aft acceleration of the tower top (in metres per second
    #   squared, 10-min mean); set from Penmanshiel, where it caught most of the
    #   turbines' own oscillation stops (see `has_excessive_oscillation`)
    maximum_fore_aft_acceleration: float = field(default=0.17, kw_only=True)

    # Highest permissible side-to-side acceleration of the tower top (in metres per
    #   second squared, 10-min mean)
    maximum_side_to_side_acceleration: float = field(default=0.12, kw_only=True)

    """
    live state
    """
    # Current angle between the tower axis and the vertical (in radians)
    inclination: float = field(default=0.0, kw_only=True)

    # Current acceleration of the tower top along the rotor axis (in metres per second
    #   squared)
    fore_aft_acceleration: float = field(default=0.0, kw_only=True)

    # Current acceleration of the tower top across the rotor axis (in metres per second
    #   squared)
    side_to_side_acceleration: float = field(default=0.0, kw_only=True)

    """
    fault flags
    """
    # Whether the protective coating of the shell is chipped or blistered, exposing steel
    is_coating_damaged: bool = field(default=False, kw_only=True)

    # Whether nuts of the anchor bolts at the base flange are corroded
    has_corroded_anchor_nuts: bool = field(default=False, kw_only=True)

    """
    derived indicators
    """
    @property
    def body(self) -> Body:
        # returns the tower's root body, the body its faults are reported on like the
        #   `body` of the other turbine annotations
        return self.root

    @property
    def top_offset(self) -> float:
        # returns the horizontal distance in metres by which the top flange stands
        #   beside the base flange
        return self.height * math.sin(self.inclination)

    @property
    def has_excessive_oscillation(self) -> bool:
        # returns whether the tower top accelerates more than permitted in either
        #   direction. With 10-min means at Penmanshiel (2018) the limits caught 43 of 56
        #   oscillation stops of the turbines, but also some 250 windy periods without a
        #   stop on 9 turbines in 9 months: the turbines' own monitor judges seconds, not
        #   10-min means
        return (
            abs(self.fore_aft_acceleration) > self.maximum_fore_aft_acceleration
            or abs(self.side_to_side_acceleration)
            > self.maximum_side_to_side_acceleration
        )

    @classmethod
    def fault_indicators(cls) -> tuple[property, ...]:
        return (cls.has_excessive_oscillation,)


@dataclass(eq=False)
class RotorLock(SemanticAnnotation):
    """
    A mechanical safety device that physically locks the turbine's rotor in place
    to prevent it from turning.
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

@dataclass(eq=False)
class RotorLockPin(SemanticAnnotation):
    """
    A mechanical safety bolt that locks the rotor of a wind turbine to prevent
    rotational movement.
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

@dataclass(eq=False)
class Turbine(SemanticAnnotation):
    """
    A rotary machine that takes energy from a moving fluid and turns it into usable
    mechanical or electrical work.
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

@dataclass(eq=False)
class Platform(SemanticAnnotation):
    """
    An elevated structure that provides a flat surface
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

@dataclass(eq=False)
class Hatch(SemanticAnnotation):
    """
    A small, secure opening or access door typically located on top of the nacelle
    or at the base of the tower.
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

@dataclass(eq=False)
class Light(SemanticAnnotation):
    """
    A status indicator showing ok status or error status.
add: welche Farbe signalisiert was?
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

@dataclass(eq=False)
class Transformer(SemanticAnnotation):
    """
    A specialized electrical device that increases the low-voltage electricity generated by
    a wind turbine up to a higher medium or high voltage.
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

@dataclass(eq=False)
class MainBearing(SemanticAnnotation):
    """
     A heavy-duty mechanical component in the turbine's nacelle that supports the main shaft,
     rotor hub, and blades.
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

@dataclass(eq=False)
class YawBearing(SemanticAnnotation):
    """
     A large mechanical slewing ring positioned at the junction between the wind turbine tower
     and the nacelle.
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

@dataclass(eq=False)
class Grease_Collector(SemanticAnnotation):
    """
    A container designed to catch and store excess grease i.e. from the main bearing,
    generator bearing.
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

@dataclass(eq=False)
class Bolt(SemanticAnnotation):
    """
    A fastener to hold together multiple components.
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

    #class Fault_state(Enum):
    #    NOMINAL = 1
    #    CORROSION = 2

    #### fault flags (as a state)
    #fault_state: "Fault_state" = field(default=Fault_state.NOMINAL, kw_only=True)

    #def get_state(self):
    #   return self.fault_state

@dataclass(eq=False)
class Foundation(SemanticAnnotation):
    """
    A heavy structural base that anchors a wind turbine to the ground or seabed.
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

@dataclass(eq=False)
class MainShaft(SemanticAnnotation):
    """
    A large, heavy steel cylinder that connects the rotor hub to the gearbox or generator.
    """

    # The main shaft body connecting the hub and drivetrain
    body: Optional[Body] = None

    # Whether the main shaft is mounted in the drivetrain
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

    """
    live state
    """
    # Current resultant bending moment acting on the low-speed shaft (in kilonewton metres)
    # In OpenFast: LSSGagMza, LSSGagMya
    bending_moment: float = field(default=0.0, kw_only=True)

    # Current speed of the main shaft (in radians/s)
    rotational_speed: float = field(default=0.0, kw_only=True)

    #### shaft joint
    def joint(self):
        # returns the joint that moves the main shaft body
        if self.body is None:
            return None

        # checks directly from parent connection(=Joint) of body
        if hasattr(self.body, "parent_connection") and self.body.parent_connection:
            conn_name = str(self.body.parent_connection.name).lower()
            # get the parent that has main_shaft in name
            if "main_shaft" in conn_name:
                return self.body.parent_connection
        return None

    def rotate(self, angle):
        # sets the angle position of main shaft joint
        j = self.joint()
        if j is not None:
            j.position = angle
            if hasattr(self, "_world") and self._world:
                self._world.update_forward_kinematics()

        else:
            print(f"No 'main_shaft_joint' found!'")

@dataclass(eq=False)
class FastShaft(SemanticAnnotation):
    """
    A secondary rotating rod that connects the gearbox output to the generator.
    Spins at high speed.
    Reaches from brake to generator.
    """

@dataclass(eq=False)
class Coupling(SemanticAnnotation):
    """
    A mechanical device that connects two rotating shafts.
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

@dataclass(eq=False)
class Converter(SemanticAnnotation):
    """
    A power electronics system that transforms the energy produced by the generator into
    a stable electrical energy.
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

@dataclass(eq=False)
class Controller(SemanticAnnotation):
    """
    """

@dataclass(eq=False)
class GroundController(Controller):
    """
    """

@dataclass(eq=False)
class HydraulicUnit(SemanticAnnotation):
    """
    """

@dataclass(eq=False)
class CoolingUnit(SemanticAnnotation):
    """
    Art der Kühlung? Untertypen?
    Zustand: coolant level
    """
    # shows the assembly state
    assembly_state: AssemblyState = field(default=AssemblyState.UNASSEMBLED, kw_only=True)

@dataclass(eq=False)
class NacelleCoolingUnit(CoolingUnit):
    """
    """

@dataclass(eq=False)
class TransformerCoolingUnit(CoolingUnit):
    """
    """

@dataclass(eq=False)
class Bedplate(SemanticAnnotation):
    """
    A central load-bearing component in the nacelle.
    """

@dataclass(eq=False)
class ConverterCabinet(Cabinet, HasDoors):
    """
    """

@dataclass(eq=False)
class ControllerCabinet(Cabinet, HasDoors):
    """
    """

@dataclass(eq=False)
class Lift(SemanticAnnotation):
    """
    """


