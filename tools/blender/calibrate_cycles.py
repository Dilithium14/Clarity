# Cycles unit calibration for the Backrooms export (the design notes, "Units and calibration").
# Builds its own scene from factory settings: a square area light (0.59 m, 10 W, spread 180°, facing down) 2 m above a
# white Lambertian floor (albedo 0.8), and beside it a 0.5 m emission-shader patch of strength 1, white, facing the
# camera. An orthographic camera looks straight down. Renders scene-linear EXR with the Standard view transform.
# With a third argument "nodes", the light also gets the node tree the Backrooms' lights use: Emission(Blackbody 3700 K,
# strength 6) into the light output, which multiplies its power by the strength and its color by the blackbody's.
# Run: blender -b --factory-startup --python calibrate_cycles.py -- <out.exr> [nodes]
import sys

import bpy

args = sys.argv[sys.argv.index('--') + 1:]
out = args[0]
light_nodes = len(args) > 1 and args[1] == 'nodes'
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 1024
scene.cycles.use_denoising = False
scene.cycles.max_bounces = 1  # direct light only: the floor's radiance is albedo/pi times the light's irradiance
scene.render.resolution_x = 256
scene.render.resolution_y = 256
scene.render.image_settings.file_format = 'OPEN_EXR'
scene.render.image_settings.color_depth = '32'
scene.view_settings.view_transform = 'Standard'
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0
scene.view_settings.look = 'None'
scene.world = bpy.data.worlds.new('black')
scene.world.use_nodes = True
scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.0

floor_mat = bpy.data.materials.new('floor')
floor_mat.use_nodes = True
nodes = floor_mat.node_tree.nodes
nodes.clear()
diffuse = nodes.new('ShaderNodeBsdfDiffuse')
diffuse.inputs['Color'].default_value = (0.8, 0.8, 0.8, 1.0)
diffuse.inputs['Roughness'].default_value = 0.0
output = nodes.new('ShaderNodeOutputMaterial')
floor_mat.node_tree.links.new(diffuse.outputs['BSDF'], output.inputs['Surface'])
bpy.ops.mesh.primitive_plane_add(size=8.0, location=(0.0, 0.0, 0.0))
bpy.context.object.data.materials.append(floor_mat)

patch_mat = bpy.data.materials.new('patch')
patch_mat.use_nodes = True
nodes = patch_mat.node_tree.nodes
nodes.clear()
emission = nodes.new('ShaderNodeEmission')
emission.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
emission.inputs['Strength'].default_value = 1.0
output = nodes.new('ShaderNodeOutputMaterial')
patch_mat.node_tree.links.new(emission.outputs['Emission'], output.inputs['Surface'])
bpy.ops.mesh.primitive_plane_add(size=0.5, location=(2.5, 2.5, 0.01))
patch = bpy.context.object
patch.data.materials.append(patch_mat)
patch.visible_diffuse = False  # its light mustn't reach the floor
patch.visible_shadow = False

light_data = bpy.data.lights.new('area', type='AREA')
light_data.shape = 'SQUARE'
light_data.size = 0.59
light_data.energy = 10.0
light_data.color = (1.0, 1.0, 1.0)
light_data.spread = 3.14159265
if light_nodes:
    light_data.use_nodes = True
    tree = light_data.node_tree
    tree.nodes.clear()
    blackbody = tree.nodes.new('ShaderNodeBlackbody')
    blackbody.inputs['Temperature'].default_value = 3700.0
    emission = tree.nodes.new('ShaderNodeEmission')
    emission.inputs['Strength'].default_value = 6.0
    output = tree.nodes.new('ShaderNodeOutputLight')
    tree.links.new(blackbody.outputs['Color'], emission.inputs['Color'])
    tree.links.new(emission.outputs['Emission'], output.inputs['Surface'])
light = bpy.data.objects.new('area', light_data)
light.location = (0.0, 0.0, 2.0)
scene.collection.objects.link(light)
light.visible_camera = False

camera_data = bpy.data.cameras.new('camera')
camera_data.type = 'ORTHO'
camera_data.ortho_scale = 8.0
camera = bpy.data.objects.new('camera', camera_data)
camera.location = (0.0, 0.0, 1.0)  # below the light, so it can't block the view; ortho sees the floor straight on
scene.collection.objects.link(camera)
scene.camera = camera
light.hide_render = False

scene.render.filepath = out
bpy.ops.render.render(write_still=True)
print('CALIBRATION written', out)
