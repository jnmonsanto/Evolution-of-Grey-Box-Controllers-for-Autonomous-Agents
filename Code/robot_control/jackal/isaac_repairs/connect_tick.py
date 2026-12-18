"""Run in Isaac Script Editor with hospital scene open and stopped; no save."""
import omni.graph.core as og
import omni.usd
# Historical graph patch; the corrected scene already contains this connection.
# Use a stopped hospital scene as requested above; no playback guard is enforced.
root = '/root/hospital/jackal/Graphs/differential_controller'
source = root + '/OnPlaybackTick.outputs:tick'
target = root + '/ros2_subscribe_twist.inputs:execIn'
# Look up the subscriber execution input before attempting a graph modification.
stage = omni.usd.get_context().get_stage()
attribute = stage.GetAttributeAtPath(target)
if not attribute:
    raise RuntimeError('Open the configured Jackal hospital scene first.')
# Keep existing connections intact. Only an unconnected input receives the tick;
# existing connections are reported without checking whether their source is correct.
if attribute.GetConnections():
    print('Existing execution connections:', attribute.GetConnections())
else:
    # Author through the current edit target, not an explicit session-layer context.
    # No save is issued here, but a later user save may persist the modification.
    og.Controller.connect(og.Controller.attribute(source), og.Controller.attribute(target))
    print('Added Playback Tick -> Twist subscriber in memory. No USD saved.')
