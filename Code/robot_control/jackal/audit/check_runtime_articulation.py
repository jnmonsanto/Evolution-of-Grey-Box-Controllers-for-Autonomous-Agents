"""Read-only runtime articulation check. Run while Isaac is PLAYING."""
import omni.timeline
import omni.physics.tensors as tensors
import omni.usd
from pxr import UsdGeom
# Require Play so tensor views can inspect an initialized physics scene.
if not omni.timeline.get_timeline_interface().is_playing():
    raise RuntimeError('Run while Isaac is playing.')
print('\n=== RUNTIME ARTICULATION ===')
print('Tensor module:', getattr(tensors, '__file__', 'unknown'))
# Probe supported backends independently; availability varies by Isaac installation.
# Read runtime link/DOF metadata, poses and velocities from the matched view.
# Pose ordering is position followed by quaternion x,y,z,w; no commands are sent.
found = False
for backend in ('physx', 'newton'):
    try:
        # Warp supports both CPU and GPU simulation pipelines.
        # Create a world-root tensor view and select the Jackal articulation by path.
        simulation = tensors.create_simulation_view('warp', backend=backend)
        simulation.set_subspace_roots('/')
        view = simulation.create_articulation_view('/root/hospital/jackal')
        print('Backend:', backend, 'articulation count:', view.count)
        # An empty match is not a valid articulation; try the other backend.
        if not view.count:
            continue
        found = True
        print('Link count:', view.max_links, 'DOF count:', view.max_dofs)
        meta = view.shared_metatype
        for name in ('link_names', 'dof_names'):
            print(name, ':', getattr(meta, name, 'unavailable'))
        print('Physics link poses [x,y,z,qx,qy,qz,qw]:', view.get_link_transforms().numpy())
        print('Joint velocities:', view.get_dof_velocities().numpy())
        break
    # Report backend/API failures and continue probing rather than claim success.
    # Historical runs could not read either backend; no runtime result is implied.
    except Exception as error:
        print('Backend', backend, 'unavailable:', error)
if not found:
    print('No readable Jackal articulation found. Include physics warnings with this output.')
# Print authored USD translations as separate diagnostic context. These are
# not a substitute for physics tensor poses or evidence of a working articulation.
stage = omni.usd.get_context().get_stage()
cache = UsdGeom.XformCache()
for suffix in ('', '/front_left_wheel_link', '/front_right_wheel_link',
               '/rear_left_wheel_link', '/rear_right_wheel_link'):
    prim = stage.GetPrimAtPath('/root/hospital/jackal' + suffix)
    print('USD pose', str(prim.GetPath()), cache.GetLocalToWorldTransform(prim).ExtractTranslation())
print('=== END ===')
