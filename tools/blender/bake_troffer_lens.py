"""Bakes the Backrooms' troffer lens in Cycles (decision 0253): the tubes' light that leaves it toward the room, and how
much of the room's light it gives back. The lens is glass at roughness 0.8 whose IOR a diamond image drives, mostly below
1, so it spreads the tubes a few millimeters behind it over the whole panel. Traced live that is a rare, very bright
sample per pixel; and since the fixture lights nothing else (decision 0127), only its look from below matters.

    blender -b --factory-startup <a copy of the .blend> --python tools/blender/bake_troffer_lens.py

Writes TrofferLensGlow.png (sRGB; 1.0 is GLOW_UNITS of Blender's emission strength) and TrofferLensReflectance.png into
assets/backrooms/lens, both in the lens's UVs. export_backrooms.py puts them on the lens. Rerun after changing the
fixture's model or materials. The .blend isn't saved.
"""

import math
import os
import tempfile

import bpy
import numpy as np

LENS_MATERIAL = 'TrofferLightTransparentPlastic'
TUBE_MATERIAL = 'Emissive2'
GLOW_UNITS = 32.0  # the tubes read about 90 behind the lens; white at any exposure that shows the room
SIZE = 2048

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'assets', 'backrooms')


def srgb(linear):
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)


def save(name, pixels):
    """`pixels`: rows bottom first, linear, 3 channels."""
    image = bpy.data.images.new(name, SIZE, SIZE, alpha=False)
    image.pixels.foreach_set(np.dstack([srgb(pixels), np.ones((SIZE, SIZE))]).astype(np.float32).ravel())
    image.filepath_raw = os.path.normpath(os.path.join(ASSETS, 'lens', name + '.png'))
    image.file_format = 'PNG'
    image.save()
    print(f'BAKE {name}: mean {pixels.mean(axis=(0, 1)).round(4)}')


def main():
    scene = bpy.context.scene
    material = bpy.data.materials[LENS_MATERIAL]
    pattern = next(node.image for node in material.node_tree.nodes if node.bl_idname == 'ShaderNodeTexImage')
    # The .blend points at the fixture model's own folder; the scene's textures folder holds a copy.
    file = pattern.filepath.replace('\\', '/').rsplit('/', 1)[-1]
    pattern.filepath = os.path.normpath(os.path.join(ASSETS, 'textures', file))
    pattern.reload()
    if not pattern.size[0]:
        raise SystemExit(f'BAKE {pattern.filepath} is missing: without the diamonds the lens is plain')
    fixture = next(obj for obj in bpy.data.objects if obj.type == 'MESH' and
                   any(slot.material == material for slot in obj.material_slots))
    for obj in bpy.data.objects:
        obj.hide_render = obj != fixture
    for collection in bpy.data.collections:
        collection.hide_render = False

    def show(layer):
        layer.exclude = layer.holdout = layer.indirect_only = False
        for child in layer.children:
            show(child)

    show(bpy.context.view_layer.layer_collection)

    # The lens's rectangle in the world and its UVs' axes there, from its first polygon.
    mesh = fixture.data
    slot = next(i for i, s in enumerate(fixture.material_slots) if s.material == material)
    corners = [(fixture.matrix_world @ mesh.vertices[mesh.loops[loop].vertex_index].co, mesh.uv_layers.active.data[loop].uv)
               for polygon in mesh.polygons if polygon.material_index == slot for loop in polygon.loop_indices]
    points = np.array([point[:] for point, _ in corners])
    uvs = np.array([uv[:] for _, uv in corners])
    low, high = points.min(axis=0), points.max(axis=0)
    fit = np.linalg.lstsq(np.c_[points[:, :2], np.ones(len(points))], uvs, rcond=None)[0].T  # uv = fit (x, y, 1)
    if np.abs(np.c_[points[:, :2], np.ones(len(points))] @ fit.T - uvs).max() > 1e-3 or high[2] - low[2] > 1e-3:
        raise SystemExit('BAKE the lens is not one flat rectangle with its UVs along its sides')

    camera = bpy.data.objects.new('bake', bpy.data.cameras.new('bake'))
    scene.collection.objects.link(camera)
    scene.camera = camera
    width, depth = high[0] - low[0], high[1] - low[1]
    camera.data.type = 'ORTHO'
    camera.data.sensor_fit = 'VERTICAL'
    camera.data.ortho_scale = depth
    camera.data.clip_start = 0.001
    camera.location = ((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2] - 1.0)
    camera.rotation_euler = (math.pi, 0.0, 0.0)  # up; the image's right is +X and its top is -Y
    world = bpy.data.worlds.new('bake')
    world.use_nodes = True
    background = world.node_tree.nodes['Background'].inputs['Color']
    scene.world = world

    preferences = bpy.context.preferences.addons['cycles'].preferences
    preferences.compute_device_type = 'OPTIX'
    preferences.get_devices()
    for device in preferences.devices:
        device.use = device.type == 'OPTIX'
    scene.render.engine = 'CYCLES'
    cycles = scene.cycles
    cycles.device = 'GPU'
    cycles.use_adaptive_sampling = False
    cycles.use_denoising = True
    cycles.denoiser = 'OPENIMAGEDENOISE'
    cycles.denoising_input_passes = 'RGB'
    cycles.sample_clamp_direct = cycles.sample_clamp_indirect = 0.0
    # The bounce limits stay the .blend's own (4 glossy and 4 diffuse): the look it was authored with. At 32 the glow
    # beside the tubes is twice as bright.
    render = scene.render
    render.use_compositing = render.use_sequencer = False
    render.resolution_percentage = 100
    render.resolution_x, render.resolution_y = round(SIZE * width / depth), SIZE
    render.image_settings.file_format = 'OPEN_EXR'
    render.image_settings.color_depth = '32'

    def shot(samples, sky):
        """The lens seen straight on, in its UVs: rows bottom first, linear."""
        background.default_value = (sky, sky, sky, 1.0)
        cycles.samples = samples
        render.filepath = os.path.join(tempfile.gettempdir(), 'troffer_lens_bake.exr')
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(render.filepath, check_existing=False)
        columns, rows = image.size
        pixels = np.empty(columns * rows * 4, np.float32)
        image.pixels.foreach_get(pixels)
        pixels = pixels.reshape(rows, columns, 4)[..., :3]
        os.remove(render.filepath)
        v, u = np.meshgrid((np.arange(SIZE) + 0.5) / SIZE, (np.arange(SIZE) + 0.5) / SIZE, indexing='ij')
        inverse = np.linalg.inv(fit[:, :2])
        x, y = np.einsum('ij,jkl->ikl', inverse, np.stack([u - fit[0, 2], v - fit[1, 2]]))
        column = np.clip((x - low[0]) / width * columns, 0, columns - 1).astype(int)
        row = np.clip((high[1] - y) / depth * rows, 0, rows - 1).astype(int)  # the bottom row is at +Y
        return pixels[row, column]

    save('TrofferLensGlow', shot(1024, 0.0) / GLOW_UNITS)
    for node in bpy.data.materials[TUBE_MATERIAL].node_tree.nodes:
        for name in ('Strength', 'Emission Strength'):
            if name in node.inputs:
                for link in list(node.inputs[name].links):
                    bpy.data.materials[TUBE_MATERIAL].node_tree.links.remove(link)
                node.inputs[name].default_value = 0.0
    save('TrofferLensReflectance', shot(256, 1.0))


main()
