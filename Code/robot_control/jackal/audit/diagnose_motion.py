"""Run in Isaac Script Editor during a movement command. Read-only diagnostics."""
import omni.graph.core as og
import omni.usd
import omni.timeline
from pxr import Usd, UsdPhysics

# Read the open stage and report playback state; this script sends no commands.
stage = omni.usd.get_context().get_stage()
root = '/root/hospital/jackal'
graph = root + '/Graphs/differential_controller'
print('\n=== MOTION DIAGNOSTICS ===')
print('Playing:', omni.timeline.get_timeline_interface().is_playing())
# Trace the command path from ROS subscriber through differential-drive outputs
# to front-wheel names/velocities. Run during a separately issued movement command.
for suffix in (
    'ros2_subscribe_twist.outputs:linearVelocity',
    'ros2_subscribe_twist.outputs:angularVelocity',
    'DifferentialController.inputs:linearVelocity',
    'DifferentialController.inputs:angularVelocity',
    'DifferentialController.outputs:velocityCommand',
    'ArrayNames.outputs:array',
    'ArticulationController.inputs:jointNames',
    'ArticulationController.inputs:velocityCommand',
):
    try:
        print(suffix, '=', og.Controller.get(og.Controller.attribute(graph + '/' + suffix)))
    # Keep reporting remaining graph values if one attribute/API is unavailable.
    except Exception as error:
        print(suffix, 'ERROR:', error)
# Inspect authored root schemas and joint settings to explain missing motion.
# Drive target attributes are USD settings, not necessarily current runtime speeds.
robot = stage.GetPrimAtPath(root)
print('Robot exists:', bool(robot))
if robot:
    print('Root schemas:', robot.GetAppliedSchemas())
    for name in ('physics:rigidBodyEnabled', 'physics:kinematicEnabled'):
        print(name, '=', robot.GetAttribute(name).Get())
    # Include inactive joints so disabled portions of the articulation remain visible.
    for prim in Usd.PrimRange(robot, Usd.PrimAllPrimsPredicate):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            print('JOINT:', prim.GetPath(), 'active=', prim.IsActive())
            for name in ('physics:jointEnabled', 'physics:body0', 'physics:body1',
                         'drive:angular:physics:stiffness', 'drive:angular:physics:damping',
                         'drive:angular:physics:maxForce', 'drive:angular:physics:targetVelocity'):
                prop = prim.GetProperty(name)
                # Relationships expose target paths; ordinary attributes expose stored values.
                if prop:
                    value = prop.GetTargets() if isinstance(prop, Usd.Relationship) else prop.Get()
                    print(' ', name, '=', value)
print('=== END ===\n')
