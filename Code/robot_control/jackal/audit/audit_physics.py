"""Read-only audit of live Jackal rigid bodies, collisions and joint endpoints."""
import omni.usd
from pxr import Usd, UsdPhysics
# Acquire the open Isaac stage; fail explicitly if the expected robot is absent.
stage = omni.usd.get_context().get_stage()
root = stage.GetPrimAtPath('/root/hospital/jackal')
if not root:
    raise RuntimeError('Jackal not found')
print('\n=== JACKAL PHYSICS AUDIT ===')
# Traverse authored descendants including inactive prims, which can explain
# missing wheel bodies or joints without changing the stage.
for prim in Usd.PrimRange(root, Usd.PrimAllPrimsPredicate):
    # Report rigid-body and collision schemas separately; neither proves runtime motion.
    if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.CollisionAPI):
        print('PHYSICS', prim.GetPath(), 'active=', prim.IsActive(),
              'rigid=', prim.HasAPI(UsdPhysics.RigidBodyAPI),
              'collision=', prim.HasAPI(UsdPhysics.CollisionAPI))
    # Inspect each revolute joint and both body relationships, including inactive joints.
    if prim.IsA(UsdPhysics.RevoluteJoint):
        print('JOINT', prim.GetPath(), 'active=', prim.IsActive())
        for key in ('physics:body0', 'physics:body1'):
            for path in prim.GetRelationship(key).GetTargets():
                body = stage.GetPrimAtPath(path)
                resolved = body
                # Walk ancestors to find the effective rigid body of each authored endpoint.
                # Two endpoints resolving to the same body reveal the original topology problem.
                while resolved and not resolved.HasAPI(UsdPhysics.RigidBodyAPI):
                    resolved = resolved.GetParent()
                print(' ', key, path, '-> rigid body:',
                      resolved.GetPath() if resolved else 'NONE')
print('=== END AUDIT ===')
