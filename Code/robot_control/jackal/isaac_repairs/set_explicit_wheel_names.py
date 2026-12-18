"""Run STOPPED in Isaac. Bypass the malformed front joint-name array."""
import omni.usd
import omni.timeline
import omni.graph.core as og
from pxr import Usd
# Historical successful name-mapping patch; already saved in the corrected scene.
# Run only for deliberate recovery, with playback stopped.
if omni.timeline.get_timeline_interface().is_playing():
    raise RuntimeError('Stop playback first.')
# Target the two existing controllers; this script does not create missing nodes.
stage = omni.usd.get_context().get_stage()
graph = '/root/hospital/jackal/Graphs/differential_controller'
# Apply only session-layer overrides, with no disk save or automatic rollback.
# A missing later controller can leave the earlier controller already modified.
with Usd.EditContext(stage, stage.GetSessionLayer()):
    for name, joints in (
        ('ArticulationController', ['front_left_wheel_joint_01', 'front_right_wheel_joint_01']),
        ('RearArticulationController', ['rear_left_wheel_joint_01', 'rear_right_wheel_joint_01']),
    ):
        path = graph + '/' + name + '.inputs:jointNames'
        usd_attribute = stage.GetAttributeAtPath(path)
        if not usd_attribute:
            raise RuntimeError('Controller input missing: ' + path)
        # Disconnect every incoming name source before supplying a literal token list.
        # Copy the connection list because disconnect mutates the original graph.
        for source in list(usd_attribute.GetConnections()):
            og.Controller.disconnect(og.Controller.attribute(str(source)), og.Controller.attribute(path))
        # Clear remaining authored connections, then set and print left/right names.
        # Velocity and execution routing are retained; this changes only joint selection.
        usd_attribute.ClearConnections()
        og.Controller.set(og.Controller.attribute(path), joints)
        print(name, 'jointNames =', og.Controller.get(og.Controller.attribute(path)))
print('Names applied in session. Press Play and test a short forward command.')
