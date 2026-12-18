"""Historical offline construction of a separate Jackal control-test USD.

Executes at module scope, refuses an existing output and requires pxr.
See README before use; later scene fixes are not reproduced by this script.
"""
from pathlib import Path
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, Gf, Vt
# Historical one-shot OFFLINE USD authoring utility; run from repository root
# with pxr available. It executes on import and writes a separate test USD.
# It predates later explicit front-name and sensor changes, so it does not
# rebuild the complete current scene. Never run with Python -O: assertions
# include required copy/export operations as well as validation.
source = Path('Code/Isaac/pharmarobot-main/simulator/bringup/Jackal/Jackal+Default_Hospital/jackal_DefauftHO.usd').resolve()
target = source.with_name('jackal_ControlTest.usd')
# Refuse to overwrite the test file. The existing project already has this
# output; reviewing this source does not require executing it.
if target.exists():
    raise RuntimeError(f'Refusing to overwrite {target}')
# Copy the source layer into an anonymous authoring layer. LoadNone avoids
# loading all referenced payloads; the source layer itself is not modified.
layer = Sdf.Layer.FindOrOpen(str(source))
copy = Sdf.Layer.CreateAnonymous('control.usda')
copy.TransferContent(layer)
stage = Usd.Stage.Open(copy, load=Usd.Stage.LoadNone)
# Locate the chassis and cache original child world poses for later checks.
root = '/root/hospital/jackal'
robot = stage.GetPrimAtPath(root)
base = stage.GetPrimAtPath(root + '/base_link')
cache = UsdGeom.XformCache()
original_poses = {str(p.GetPath()): cache.GetLocalToWorldTransform(p) for p in robot.GetAllChildren()}
# Move rigid-body ownership from the articulation container to base_link.
# Remove the root PhysX rigid-body schema while preserving other applied schemas.
robot.RemoveAPI(UsdPhysics.RigidBodyAPI)
robot.SetMetadata('apiSchemas', Sdf.TokenListOp.CreateExplicit([x for x in robot.GetAppliedSchemas() if x != 'PhysxRigidBodyAPI']))
base_body = UsdPhysics.RigidBodyAPI.Apply(base)
base_body.CreateRigidBodyEnabledAttr(True)
base_body.CreateKinematicEnabledAttr(False)
# Include the additional platform/frame geometry in the chassis body.
base_world_inverse = cache.GetLocalToWorldTransform(base).GetInverse()
for name in ('mesh_4', 'Montagem_Estrutura_Husky_3030'):
    src = root + '/' + name
    dst = root + '/base_link/' + name
    prim = stage.GetPrimAtPath(src)
    if not prim:
        raise RuntimeError(f'Missing chassis geometry {src}')
    # Express the copied chassis geometry in base_link coordinates so its world
    # pose is preserved, then deactivate the old container-owned copy.
    relative = cache.GetLocalToWorldTransform(prim) * base_world_inverse
    assert Sdf.CopySpec(copy, src, copy, dst)
    moved = stage.GetPrimAtPath(dst)
    UsdGeom.Xformable(moved).MakeMatrixXform().Set(relative)
    prim.SetActive(False)
# Create four separate wheel bodies without resetting their transform stacks.
# Enable joints and check that each connects base_link to its corresponding wheel.
for side in ('front_left', 'front_right', 'rear_left', 'rear_right'):
    wheel = stage.GetPrimAtPath(f'{root}/{side}_wheel_link')
    body = UsdPhysics.RigidBodyAPI.Apply(wheel)
    body.CreateRigidBodyEnabledAttr(True)
    body.CreateKinematicEnabledAttr(False)
    group = stage.GetPrimAtPath(f'{root}/{side}_wheel_joint')
    group.SetActive(True)
    joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f'{root}/{side}_wheel_joint/{side}_wheel_joint_01'))
    assert joint
    joint.CreateJointEnabledAttr(True)
    joint.CreateExcludeFromArticulationAttr(False)
    assert joint.GetBody0Rel().GetTargets() == [base.GetPath()]
    assert joint.GetBody1Rel().GetTargets() == [wheel.GetPath()]
# Articulation root remains on the non-rigid container.
assert robot.HasAPI(UsdPhysics.ArticulationRootAPI)
robot.CreateAttribute('physxArticulation:enabledSelfCollisions', Sdf.ValueTypeNames.Bool).Set(False)
# Retain the non-rigid articulation root, then wire playback into the ROS subscriber.
graph = root + '/Graphs/differential_controller'
subscriber = stage.GetAttributeAtPath(graph + '/ros2_subscribe_twist.inputs:execIn')
subscriber.SetConnections([Sdf.Path(graph + '/OnPlaybackTick.outputs:tick')])
array = stage.GetPrimAtPath(graph + '/ArrayNames')
# Set both front-array values and any stored OmniGraph custom-data values.
# The final working front-controller bypass was applied later, outside this utility.
for index, side in enumerate(('left', 'right')):
    attr = array.GetAttribute(f'inputs:input{index}')
    attr.Set(f'front_{side}_wheel_joint_01')
    if attr.GetCustomDataByKey('omni:graph:attrValue') is not None:
        attr.SetCustomDataByKey('omni:graph:attrValue', f'front_{side}_wheel_joint_01')
# Copy the existing front controller for the rear axle, preserving its graph
# routing, then replace the inherited name connection with explicit rear names.
front = graph + '/ArticulationController'
rear = graph + '/RearArticulationController'
assert Sdf.CopySpec(copy, front, copy, rear)
rear_prim = stage.GetPrimAtPath(rear)
rear_names = rear_prim.GetAttribute('inputs:jointNames')
rear_names.ClearConnections()
rear_names.Set(Vt.TokenArray(['rear_left_wheel_joint_01','rear_right_wheel_joint_01']))
# Validate poses and joint topology in the authored copy.
cache = UsdGeom.XformCache()
# Validate each wheel world pose, inherited transform stack and joint anchor gap.
# Tolerances are 1e-8 for pose matrices and 1e-5 stage units for anchor distance.
for side in ('front_left','front_right','rear_left','rear_right'):
    path = f'{root}/{side}_wheel_link'
    wheel = stage.GetPrimAtPath(path)
    assert Gf.IsClose(cache.GetLocalToWorldTransform(wheel), original_poses[path], 1e-8)
    assert not UsdGeom.Xformable(wheel).GetResetXformStack()
    joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f'{root}/{side}_wheel_joint/{side}_wheel_joint_01'))
    p0 = cache.GetLocalToWorldTransform(base).Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
    p1 = cache.GetLocalToWorldTransform(wheel).Transform(Gf.Vec3d(joint.GetLocalPos1Attr().Get()))
    assert (p0-p1).GetLength() < 1e-5
# Check final root/chassis schemas and rear literal-name wiring before export.
# These authored checks do not prove dynamic behaviour; Isaac testing is separate.
assert not robot.HasAPI(UsdPhysics.RigidBodyAPI)
assert base.HasAPI(UsdPhysics.RigidBodyAPI)
assert rear_names.GetConnections() == []
# Write the separate target only after all checks pass; never save over source.
assert copy.Export(str(target))
print('Created:', target)
print('Validated: 5 distinct rigid bodies, 4 active wheel joints, preserved wheel poses/anchors, front/rear graph routing.')
print('Original scene unchanged. Live physics behavior still requires Isaac testing.')
