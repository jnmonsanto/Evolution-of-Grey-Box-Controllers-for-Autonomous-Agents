"""Run STOPPED after the wheel repair. Test self-collision and audit anchors.
Session-layer changes only. Wheel/scene geometry is not moved.
"""
import omni.usd
import omni.timeline
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf
# Historical diagnostic: run stopped after reviewing the current scene.
# Despite its filename, this does not measure runtime wheel contact forces.
if omni.timeline.get_timeline_interface().is_playing():
    raise RuntimeError('Stop Isaac playback first.')
# Find the open Jackal before authoring the temporary self-collision override.
stage = omni.usd.get_context().get_stage()
root = '/root/hospital/jackal'
robot = stage.GetPrimAtPath(root)
if not robot:
    raise RuntimeError('Jackal not found.')
# Limit authoring to the session layer: disable robot self-collisions only.
# This changes scene behaviour until the override is removed; it is not read-only.
with Usd.EditContext(stage, stage.GetSessionLayer()):
    api = PhysxSchema.PhysxArticulationAPI.Apply(robot)
    previous = api.GetEnabledSelfCollisionsAttr().Get()
    api.CreateEnabledSelfCollisionsAttr(False)
print('Self-collision diagnostic test:', previous, '-> False (session only)')
print('Ground and environment collision remain enabled.')
# Evaluate default-time joint anchors without moving geometry or running physics.
cache = UsdGeom.XformCache(Usd.TimeCode.Default())
for side in ('front_left', 'front_right', 'rear_left', 'rear_right'):
    joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(
        f'{root}/{side}_wheel_joint/{side}_wheel_joint_01'))
    targets0, targets1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
    # Skip ambiguous endpoints instead of treating them as a single body pair.
    if len(targets0) != 1 or len(targets1) != 1:
        print(side, 'unexpected body targets:', targets0, targets1)
        continue
    # Transform each local anchor into world coordinates and report their separation
    # in stage units. Small gaps check authored alignment, not dynamic contacts.
    body0, body1 = (stage.GetPrimAtPath(targets0[0]), stage.GetPrimAtPath(targets1[0]))
    p0 = cache.GetLocalToWorldTransform(body0).Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
    p1 = cache.GetLocalToWorldTransform(body1).Transform(Gf.Vec3d(joint.GetLocalPos1Attr().Get()))
    gap = (p0 - p1).GetLength()
    print(side, 'joint anchor gap in stage units:', gap)
print('Press Play, then try one short forward command. Report anchor gaps and motion.')
