"""Run in Isaac Script Editor while STOPPED. Session-layer repair; no USD save.
Keeps Jackal root as chassis rigid body. Wheel transforms become independent
rigid bodies with reset transform stacks, preserving their world poses.
"""
import omni.usd
import omni.timeline
import omni.graph.core as og
from pxr import Usd, UsdGeom, UsdPhysics, Sdf

# UNSUCCESSFUL HISTORICAL REPAIR: retained for provenance, not normal operation.
# The chassis moved while wheel visuals stayed behind. The corrected scene uses
# base_link as chassis and normal transform inheritance instead of this approach.
if omni.timeline.get_timeline_interface().is_playing():
    raise RuntimeError('Use Stop before running this repair.')
# Require the old root-rigid-body topology. This assumption is deliberately
# incompatible with the corrected scene; do not replay this patch there.
stage = omni.usd.get_context().get_stage()
root = '/root/hospital/jackal'
graph = root + '/Graphs/differential_controller'
robot = stage.GetPrimAtPath(root)
if not robot or not robot.HasAPI(UsdPhysics.RigidBodyAPI):
    raise RuntimeError('Expected Jackal root rigid body is missing.')
# Cache all four wheel world poses and check groups/graph before editing.
sides = ('front_left', 'front_right', 'rear_left', 'rear_right')
cache = UsdGeom.XformCache(Usd.TimeCode.Default())
poses = {}
for side in sides:
    wheel = stage.GetPrimAtPath(f'{root}/{side}_wheel_link')
    group = stage.GetPrimAtPath(f'{root}/{side}_wheel_joint')
    if not wheel or not group:
        raise RuntimeError(f'Missing wheel or joint group: {side}; no changes made.')
    poses[side] = cache.GetLocalToWorldTransform(wheel)
if not stage.GetPrimAtPath(graph + '/ArrayNames'):
    raise RuntimeError('Control graph missing; no changes made.')

# Keep overrides in the session layer; this block is not transactional.
# A failure after authoring begins can leave partial overrides in that session.
with Usd.EditContext(stage, stage.GetSessionLayer()):
    for side in sides:
        wheel = stage.GetPrimAtPath(f'{root}/{side}_wheel_link')
        xform = UsdGeom.Xformable(wheel)
        # Reset breaks transform inheritance from the parent rigid body.
        xform.MakeMatrixXform().Set(poses[side])
        xform.SetResetXformStack(True)
        # Enable each wheel as a non-kinematic rigid body and activate its joint group.
        # Joint validation occurs after these writes, so failure does not undo them.
        rigid = UsdPhysics.RigidBodyAPI.Apply(wheel)
        rigid.CreateRigidBodyEnabledAttr(True)
        rigid.CreateKinematicEnabledAttr(False)
        stage.GetPrimAtPath(f'{root}/{side}_wheel_joint').SetActive(True)
        joint = stage.GetPrimAtPath(f'{root}/{side}_wheel_joint/{side}_wheel_joint_01')
        if not joint or not joint.IsA(UsdPhysics.RevoluteJoint):
            raise RuntimeError(f'Expected revolute joint missing for {side}')
        print('Enabled independent wheel body and joint:', side)

    # Earlier front-name array attempt; later replaced by explicit controller names.
    names = stage.GetPrimAtPath(graph + '/ArrayNames')
    names.GetAttribute('inputs:input0').Set('front_left_wheel_joint_01')
    names.GetAttribute('inputs:input1').Set('front_right_wheel_joint_01')

    # Add the rear controller only if absent, then configure its target and names.
    rear_path = graph + '/RearArticulationController'
    if not stage.GetPrimAtPath(rear_path):
        og.Controller.create_node(rear_path, 'isaacsim.core.nodes.IsaacArticulationController')

    # Full paths avoid relative-name resolution against a controller with no
    # graph context. Reapply values and missing edges after a partial failure.
    og.Controller.set(og.Controller.attribute(rear_path + '.inputs:targetPrim'), [Sdf.Path(root)])
    og.Controller.set(og.Controller.attribute(rear_path + '.inputs:jointNames'),
                      ['rear_left_wheel_joint_01', 'rear_right_wheel_joint_01'])
    # Route execution ticks and differential wheel velocities to the rear axle.
    # Add missing edges only; the printed confirmation also covers pre-existing edges.
    for source, target in (
        (graph + '/OnPlaybackTick.outputs:tick', rear_path + '.inputs:execIn'),
        (graph + '/DifferentialController.outputs:velocityCommand', rear_path + '.inputs:velocityCommand'),
    ):
        target_usd = stage.GetAttributeAtPath(target)
        if Sdf.Path(source) not in target_usd.GetConnections():
            og.Controller.connect(og.Controller.attribute(source), og.Controller.attribute(target))
        print('Connected:', source, '->', target)

print('Repair applied to SESSION LAYER only; original USD not saved.')
print('Press Play. Check physics warnings before sending movement commands.')
