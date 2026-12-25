# Cycles' sheen in a furnace, for the sheen lobe's cross-validation (M10 step 5, decision 0192): a plane under a
# uniform white sky (strength 1, so every direction brings radiance 1) seen by an orthographic camera at view angle
# theta reflects exactly its directional albedo at cos(theta). Two materials per (roughness, angle):
# - "sheen": the Sheen BSDF node alone (Microfiber, white): the layer's albedo R(mu_o), the table's third column;
# - "principled": the Principled BSDF with a gray diffuse base (color 0.5, no specular, roughness 1) under sheen weight 1,
#   white tint: R(mu_o) + (1 - R(mu_o)) * 0.5 if Cycles layers the base by 1 - R as the engine does.
# Writes a JSON list of {material, roughness, degrees, value} (the render's mean, red channel).
# Run: blender -b --factory-startup --python sheen_cycles.py -- <out.json>
import json
import math
import os
import sys
import tempfile

import bpy

args = sys.argv[sys.argv.index('--') + 1:]
out = args[0]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 4096
scene.cycles.use_denoising = False
scene.cycles.max_bounces = 1  # the plane can't see itself: the sky's direct light is everything
scene.render.resolution_x = 16
scene.render.resolution_y = 16
scene.render.image_settings.file_format = 'OPEN_EXR'
scene.render.image_settings.color_depth = '32'
scene.view_settings.view_transform = 'Standard'
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0
scene.view_settings.look = 'None'
scene.world = bpy.data.worlds.new('white')
scene.world.use_nodes = True
scene.world.node_tree.nodes['Background'].inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 1.0


def material(kind, roughness):
    mat = bpy.data.materials.new(f'{kind} {roughness}')
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    output = nodes.new('ShaderNodeOutputMaterial')
    if kind == 'sheen':
        bsdf = nodes.new('ShaderNodeBsdfSheen')
        bsdf.distribution = 'MICROFIBER'
        bsdf.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
        bsdf.inputs['Roughness'].default_value = roughness
    else:
        bsdf = nodes.new('ShaderNodeBsdfPrincipled')
        bsdf.inputs['Base Color'].default_value = (0.5, 0.5, 0.5, 1.0)
        bsdf.inputs['Roughness'].default_value = 1.0
        bsdf.inputs['Specular IOR Level'].default_value = 0.0
        bsdf.inputs['Sheen Weight'].default_value = 1.0
        bsdf.inputs['Sheen Roughness'].default_value = roughness
        bsdf.inputs['Sheen Tint'].default_value = (1.0, 1.0, 1.0, 1.0)
    mat.node_tree.links.new(bsdf.outputs['BSDF'], output.inputs['Surface'])
    return mat


bpy.ops.mesh.primitive_plane_add(size=1000.0, location=(0.0, 0.0, 0.0))
plane = bpy.context.object
camera_data = bpy.data.cameras.new('camera')
camera_data.type = 'ORTHO'
camera_data.ortho_scale = 0.5
camera = bpy.data.objects.new('camera', camera_data)
scene.collection.objects.link(camera)
scene.camera = camera

results = []
folder = tempfile.mkdtemp()
for kind in ('sheen', 'principled'):
    for roughness in (0.3, 0.5, 0.8):
        plane.data.materials.clear()
        plane.data.materials.append(material(kind, roughness))
        for degrees in (0.0, 45.0, 70.0, 80.0):
            # Looking down at the plane's center from `degrees` off its normal, in the xz plane.
            theta = math.radians(degrees)
            camera.location = (10.0 * math.sin(theta), 0.0, 10.0 * math.cos(theta))
            camera.rotation_euler = (0.0, theta, 0.0)
            path = os.path.join(folder, f'{kind}_{roughness}_{degrees}.exr')
            scene.render.filepath = path
            bpy.ops.render.render(write_still=True)
            image = bpy.data.images.load(path)
            pixels = image.pixels[:]
            red = pixels[0::4]
            results.append({'material': kind, 'roughness': roughness, 'degrees': degrees,
                            'value': sum(red) / len(red)})
            bpy.data.images.remove(image)
            print(results[-1])
with open(out, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=1)
