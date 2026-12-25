"""Bakes the Calabi-Yau surface's metal into its UVs (decision 0256): AnisotropicMetal's rings, a noise of the distance
from the object's center that glTF can't carry, with MetalCubeSphereSuzanne's silver tint, smudges, and part of its
polish.

    blender -b --factory-startup <a copy of the .blend> --python tools/blender/bake_brushed_metal.py

Writes BrushedMetalRoughness.png (linear, gray, Cycles' roughness) and BrushedMetalColor.png (sRGB) into
assets/backrooms/brushed, at the surface's rest shape, each texel the mean of its own area. export_backrooms.py puts them
on CalabiYauMetal. Rerun after changing either material or the surface (calabi_yau_surface.gltf). The .blend isn't saved.
"""

import os

import bpy
import numpy as np

RINGS = 'AnisotropicMetal'
SILVER = 'MetalCubeSphereSuzanne'
SIZE = 4096  # the finest rings that show are about 3.5 mm wide, 3 texels

# The blend, chosen by eye and by its noise in motion (decision 0256).
ROUGHNESS = 0.32  # between the rings' 0.48 and the silver's 0.12
RING_CONTRAST = 1.5  # the rings' own in roughness, times this
GROOVE_SHADE = 1.2  # how far a groove rougher than the mean darkens the color, so the rings show without a lamp

ASSETS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'assets'))


def save(name, pixels, colorspace):
    """`pixels`: rows bottom first, as stored, 3 channels."""
    image = bpy.data.images.new(name, SIZE, SIZE, alpha=False)
    image.colorspace_settings.name = colorspace
    image.pixels.foreach_set(np.dstack([np.clip(pixels, 0.0, 1.0), np.ones((SIZE, SIZE))]).astype(np.float32).ravel())
    folder = os.path.join(ASSETS, 'backrooms', 'brushed')
    os.makedirs(folder, exist_ok=True)
    image.filepath_raw = os.path.join(folder, name + '.png')
    image.file_format = 'PNG'
    image.save()


def main():
    silver = bpy.data.materials[SILVER].node_tree
    metal = bpy.data.materials[RINGS].copy()
    scene = bpy.data.scenes.new('bake')
    bpy.context.window.scene = scene
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(ASSETS, 'generated', 'calabi_yau_surface.gltf'))
    surface = max((obj for obj in bpy.data.objects if obj not in before and obj.type == 'MESH'),
                  key=lambda obj: len(obj.data.vertices))
    surface.modifiers.clear()  # the rest shape
    surface.data.materials.clear()
    surface.data.materials.append(metal)
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    bpy.ops.object.select_all(action='DESELECT')
    surface.select_set(True)
    bpy.context.view_layer.objects.active = surface

    tree = metal.node_tree
    principled = next(node for node in tree.nodes if node.bl_idname == 'ShaderNodeBsdfPrincipled')
    emission = tree.nodes.new('ShaderNodeEmission')
    output = next(node for node in tree.nodes if node.bl_idname == 'ShaderNodeOutputMaterial')
    tree.links.new(emission.outputs['Emission'], output.inputs['Surface'])
    coordinates = tree.nodes.new('ShaderNodeTexCoord')

    def bake(socket, samples):
        tree.links.new(socket, emission.inputs['Color'])
        image = bpy.data.images.new('bake', SIZE, SIZE, alpha=False, float_buffer=True)
        image.colorspace_settings.name = 'Non-Color'
        target = tree.nodes.new('ShaderNodeTexImage')
        target.image = image
        tree.nodes.active = target
        scene.cycles.samples = samples
        bpy.ops.object.bake(type='EMIT', margin=0, use_clear=True)
        pixels = np.empty(SIZE * SIZE * 4, np.float32)
        image.pixels.foreach_get(pixels)
        pixels = pixels.reshape(SIZE, SIZE, 4)[..., :3].astype(np.float64)
        if (pixels.max(axis=2) <= 0.0).any():
            raise SystemExit('BAKE some texels have no surface')
        return pixels

    def projected(name, colorspace):
        """One of the silver's textures, from three sides, one tile a unit: no seam where two patches of UVs meet."""
        node = tree.nodes.new('ShaderNodeTexImage')
        node.image = bpy.data.images.load(os.path.join(ASSETS, 'backrooms', 'textures', name))
        node.image.colorspace_settings.name = colorspace
        node.projection = 'BOX'
        node.projection_blend = 0.4
        tree.links.new(coordinates.outputs['Object'], node.inputs['Vector'])
        return node.outputs['Color']

    rings = bake(principled.inputs['Roughness'].links[0].from_socket, 32)[..., 0]
    smudges = bake(projected('Metal049B_4K-PNG_Roughness.png', 'Non-Color'), 8)[..., 0]
    paint = bake(projected('Metal049B_4K-PNG_Color.png', 'sRGB'), 8)
    rings = rings / rings.mean() - 1.0
    roughness = ROUGHNESS * (1.0 + RING_CONTRAST * rings) * smudges / smudges.mean()

    # The silver's color is its texture mixed toward one tint; here at the brushed metal's own brightness.
    mix = next(node for node in silver.nodes if node.bl_idname == 'ShaderNodeMix')
    amount = mix.inputs[0].default_value
    tint = next(np.array(socket.default_value[:3]) for socket in mix.inputs
                if socket.name == 'B' and socket.type == 'RGBA')
    color = paint * (1.0 - amount) + tint * amount
    color *= np.mean(principled.inputs['Base Color'].default_value[:3]) / color.mean()
    color *= np.clip(1.0 - GROOVE_SHADE * rings, 0.6, 1.2)[..., None]
    print(f'BAKE roughness {roughness.mean():.4f}, deviation {roughness.std():.4f}; color {color.mean(axis=(0, 1)).round(3)}, '
          f'{(color > 1.0).any(axis=2).mean() * 100.0:.2f}% of texels clipped')
    save('BrushedMetalRoughness', np.repeat(roughness[..., None], 3, axis=2), 'Non-Color')
    color = np.clip(color, 0.0, 1.0)
    save('BrushedMetalColor', np.where(color <= 0.0031308, color * 12.92, 1.055 * color ** (1 / 2.4) - 0.055), 'sRGB')


main()
