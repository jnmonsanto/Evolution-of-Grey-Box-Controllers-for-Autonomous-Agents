"""Run with Isaac STOPPED. Change live stage only; does not save the USD."""
import omni.usd
import omni.timeline
from pxr import UsdPhysics

# Historical partial repair, superseded by the corrected saved scene.
# Stop playback before edits; this is not part of normal startup.
if omni.timeline.get_timeline_interface().is_playing():
    raise RuntimeError('Stop playback before changing the articulation.')
# Validate the right-front joint group before the first stage mutation.
stage = omni.usd.get_context().get_stage()
root = '/root/hospital/jackal'
right_group = stage.GetPrimAtPath(root + '/front_right_wheel_joint')
if not right_group:
    raise RuntimeError('Right-front joint group not found; no changes made.')
# Activate that group in the current edit target, then check both front joints.
# A later error does not roll back this activation; no session layer is selected.
right_group.SetActive(True)
for side in ('left', 'right'):
    path = f'{root}/front_{side}_wheel_joint/front_{side}_wheel_joint_01'
    joint = stage.GetPrimAtPath(path)
    if not joint or not joint.IsA(UsdPhysics.RevoluteJoint) or not joint.IsActive():
        raise RuntimeError(f'Expected active revolute joint missing: {path}')
    print('Active joint:', path)
# Populate front-array inputs in left/right order. This earlier attempt did
# not resolve the malformed array output; the accepted fix used explicit names.
# These edits remain unsaved unless another action saves the current edit layer.
array = stage.GetPrimAtPath(root + '/Graphs/differential_controller/ArrayNames')
if not array:
    raise RuntimeError('Wheel-name array not found.')
array.GetAttribute('inputs:input0').Set('front_left_wheel_joint_01')
array.GetAttribute('inputs:input1').Set('front_right_wheel_joint_01')
print('Front joint mapping set to left, right. Changes are in memory; no USD saved.')
print('Press Play and repeat the short forward command.')
