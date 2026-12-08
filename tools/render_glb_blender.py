import bpy, sys, math, mathutils
argv = sys.argv[sys.argv.index("--")+1:]
glb, outprefix = argv[0], argv[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
lo = mathutils.Vector((1e9,)*3); hi = mathutils.Vector((-1e9,)*3)
for o in objs:
    for c in o.bound_box:
        w = o.matrix_world @ mathutils.Vector(c)
        lo = mathutils.Vector([min(lo[i], w[i]) for i in range(3)]); hi = mathutils.Vector([max(hi[i], w[i]) for i in range(3)])
ctr = (lo+hi)/2; size = hi-lo; diag = size.length
# ground
bpy.ops.mesh.primitive_plane_add(size=diag*8, location=(ctr.x, ctr.y, lo.z))
g = bpy.context.active_object
gm = bpy.data.materials.new("ground"); gm.use_nodes = True
gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.30,0.31,0.33,1)
gm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
g.data.materials.append(gm)
# light
sun = bpy.data.lights.new("sun", 'SUN'); sun.energy = 3.0; sun.angle = math.radians(8)
so = bpy.data.objects.new("sun", sun); bpy.context.collection.objects.link(so)
so.rotation_euler = (math.radians(50), math.radians(10), math.radians(-35))
w = bpy.data.worlds.new("w"); w.use_nodes = True
w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55,0.6,0.7,1); w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.9
bpy.context.scene.world = w
sc = bpy.context.scene
try: sc.render.engine = 'CYCLES'
except TypeError as e: print("engine", e)
sc.cycles.samples = 40; sc.cycles.use_denoising = True; sc.cycles.device = 'CPU'
sc.render.resolution_x, sc.render.resolution_y = 1280, 800
sc.render.image_settings.file_format = 'PNG'
cam_d = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cam_d); bpy.context.collection.objects.link(cam)
sc.camera = cam; cam_d.lens = 50
def shot(name, direction, dist, elev):
    d = mathutils.Vector(direction).normalized()
    pos = ctr + mathutils.Vector((d.x*math.cos(elev), d.y*math.cos(elev), math.sin(elev))) * dist
    cam.location = pos
    cam.rotation_euler = (ctr + mathutils.Vector((0,0,size.z*0.1)) - pos).to_track_quat('-Z','Y').to_euler()
    sc.render.filepath = f"{outprefix}_{name}.png"
    bpy.ops.render.render(write_still=True)
shot("iso", (1,-1.1,0), diag*2.0, math.radians(30))
shot("front", (0,-1,0), diag*2.1, math.radians(12))
shot("back", (0,1,0), diag*2.1, math.radians(12))
print("size", size, "objects", len(objs))
