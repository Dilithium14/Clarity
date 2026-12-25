"""Exports the Backrooms test scene to glTF for the cooker (the design notes, decision 0100).

Run from the repository root, with the .blend opened read-only (this script never saves it):
    blender -b assets/backrooms/BackroomsTestingScene.blend --python tools/blender/export_backrooms.py -- assets/backrooms/export

It changes the scene in memory only, then writes backrooms.gltf, its .bin and its textures into the output folder:
- Area lights become one-sided light-only quads (extras.lightOnly) of radiance P / (pi A) times their color and their
  node tree's Emission (color, Blackbody included, and strength), the
  Cycles convention measured by tools/blender/calibrate_cycles.py (the test `the Backrooms export's units match a
  Cycles render of an area light`).
- Emission is in nits: Blender's scene-linear 1.0 is the engine's 1.0, 100 cd/m^2 (invariant 6), so every exported
  emission strength is multiplied by 100. Blackbody colors are rendered by Cycles itself and baked in as constants.
- The troffer tubes (Emissive2) are display-only (extras.displayOnly). The troffer lens is display-only too, its glass
  baked to a glow and a reflectance (bake_troffer_lens.py, decision 0253). The troffer's three materials are receive-only (extras.receiveOnly, decision 0127):
  the model is for looks and lights nothing else in the scene.
- A Color Ramp between a roughness image and the Principled roughness (OldWoodenFloor's) is baked into the image.
- Object-coordinate texture lookups (every material whose Mapping node reads them) become real UVs.
- MetalCubeSphereSuzanne gets extras.mirrorMaxRoughness (MIRROR_MATERIALS, decision 0157): replaced as a mirror.
- Procedural roughness (ROUGHNESS_BAKES) is baked by Cycles into a roughness map per object, through the object's own
  UVs (a map, not an emulation, for reliability and consistency). None is listed since 2026-11-30:
  MetalCubeSphereSuzanne's noise became the Metal049B texture set.
- Each geometry-nodes ceiling (every object with an UberCeiling node group, one per room) becomes linked duplicates
  sharing meshes; its tiles take one of 4 tint variants of a baked tile texture, in place of the material's Object
  Info > Random ramp.
- Objects in TogglableRoomLightsCollection get extras.lightGroup = "TogglableRoomLights".
- HumanRef (a scale reference) is left out, and so is every object hidden in the viewport (the eye or the monitor
  icon) or disabled in renders (what Blender hides stays out). PlayerSpawnPoint becomes a camera looking along +Y.
- Every object's action goes into one animation, 'backrooms', so the animated objects play together.
- Textures are rewritten at 8 bits and at most 4K: the cooker encodes 8-bit BC formats anyway.
- Blender's single-purpose surface shaders become the Principled BSDF glTF carries (convert_surface_shaders): Glass
  (full transmission, its IOR), Glossy (a metal), Diffuse (no specular) and Emission. Any other surface shader is named
  in an EXPORT WARNING: glTF can't carry it, and the exporter writes a default material.
- Full transmission without a transmission texture is solid glass (KHR_materials_volume, which the cooker reads as
  the solid flag), except the materials in THIN_GLASS_MATERIALS and those whose Principled BSDF has Thin Wall on.
- Solid glass carries its Principled BSDF's dispersion (Transmission Dispersion Scale and Abbe Number, OpenPBR's
  inputs) as KHR_materials_dispersion, 20 * scale / Abbe (principled_glass). glTF's exporter reads dispersion only
  from its own output node group, and keeps it only beside a volume, which this script adds after it.
- Solid glass's absorption is a Volume Absorption node on its material output's Volume socket, as Cycles renders it:
  absorption coefficient density * (1 - color) per meter. glTF's exporter writes KHR_materials_volume's attenuation
  only from its own output node group, so this script writes it (volume_absorption): attenuation distance 1 / density
  and attenuation color exp(-(1 - color)), whose -ln(color) / distance is Cycles' coefficient exactly.
- ClearCoatRed's noise, finer than a pixel from any normal distance, becomes its average (procedural_materials): glTF
  carries no noise nodes. AnisotropicMetal, which no object wears, is written as CalabiYauMetal, the name the cook gives
  the Calabi-Yau surface's material by (decision 0245), with the maps of bake_brushed_metal.py (decision 0256).
- Text, curve, surface and metaball objects become meshes (realize_non_meshes), so labels export as what Blender
  renders.
"""
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
import zlib

import bpy
import mathutils
import numpy as np

NITS_PER_UNIT = 100.0
LIGHT_GROUP_COLLECTION = 'TogglableRoomLightsCollection'
LIGHT_GROUP = 'TogglableRoomLights'
LENS_MATERIAL = 'TrofferLightTransparentPlastic'
LENS_BAKE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'assets', 'backrooms',
                                          'lens'))
LENS_GLOW_UNITS = 32.0  # bake_troffer_lens.py's GLOW_UNITS
DISPLAY_ONLY_MATERIALS = {'Emissive2', LENS_MATERIAL}
# The troffer's model is for looks: its light-only quad lights the scene, so the model reflects light toward the
# camera only (decision 0127). Used by SquareTrofferLight alone.
RECEIVE_ONLY_MATERIALS = {'Metal', LENS_MATERIAL, 'Emissive2'}
# Materials the real-time frame replaces as mirrors up to this roughness, whatever their metallic (decision 0157), as
# extras.mirrorMaxRoughness. A material's own custom property of that name, set in Blender, is exported as is.
# Metal049B's roughness map runs 0.06 to 0.25 and its metalness map dips to 0.68: without it the darker texels, and the
# mips near them, fall back to the unreplaced path in patches (Dilithium's choice: the showpiece metals as mirrors). Too
# rough a metal breaks into bright and dark pieces that way: the ceiling's grid did (decision 0254).
MIRROR_MATERIALS = {'MetalCubeSphereSuzanne': 0.5}
# Fully transmissive materials that are thin sheets (no inside), left without the solid flag. Every other one is solid
# glass: closed meshes such as the glass room's cube and sphere.
THIN_GLASS_MATERIALS = set()
TILE_MATERIAL = 'ceilingTiles'
CEILING_NODE_GROUP = 'UberCeiling'  # the ceiling generators' node group (UberCeiling_1.0), matched by prefix
TINT_VARIANTS = 4
MAX_TEXTURE_SIZE = 4096  # 8 bits at 4K
# Materials whose roughness is procedural, and the size of the roughness map baked for each object using them.
ROUGHNESS_BAKES = {}
BAKE_MARGIN = 16  # texels of padding around each UV island, so mips and filtering don't read the empty background
BAKE_SAMPLES = 16  # antialiases the noise within a texel

out_dir = os.path.abspath(sys.argv[sys.argv.index('--') + 1])
os.makedirs(out_dir, exist_ok=True)
scene = bpy.context.scene


def fail(message):
    print(f'EXPORT ERROR: {message}', flush=True)
    # Not sys.exit: in background mode with add-ons loaded, Blender 5.2 never finishes it, and the export hangs.
    os._exit(1)


# --- Blackbody colors, as Cycles computes them ---

def blackbody_colors(temperatures):
    """Renders a strength-1 emission of each temperature's Blackbody color with Cycles, in a scene of its own, and
    reads the linear Rec.709 color back: exactly what Blender shows, with no fit of our own."""
    colors = {}
    probe = bpy.data.scenes.new('blackbody probe')
    probe.render.engine = 'CYCLES'
    probe.cycles.samples = 1
    probe.cycles.use_denoising = False
    probe.render.resolution_x = 4
    probe.render.resolution_y = 4
    probe.render.image_settings.file_format = 'OPEN_EXR'
    probe.render.image_settings.color_depth = '32'
    probe.view_settings.view_transform = 'Standard'
    probe.view_settings.look = 'None'
    probe.view_settings.exposure = 0.0
    probe.view_settings.gamma = 1.0
    world = bpy.data.worlds.new('blackbody probe')
    world.use_nodes = True
    probe.world = world
    camera = bpy.data.objects.new('blackbody probe camera', bpy.data.cameras.new('blackbody probe camera'))
    camera.data.type = 'ORTHO'
    camera.data.ortho_scale = 0.5
    camera.location = (0.0, 0.0, 1.0)
    probe.collection.objects.link(camera)
    probe.camera = camera
    mesh = bpy.data.meshes.new('blackbody probe plane')
    mesh.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
    plane = bpy.data.objects.new('blackbody probe plane', mesh)
    probe.collection.objects.link(plane)
    material = bpy.data.materials.new('blackbody probe')
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    blackbody = nodes.new('ShaderNodeBlackbody')
    emission = nodes.new('ShaderNodeEmission')
    emission.inputs['Strength'].default_value = 1.0
    output = nodes.new('ShaderNodeOutputMaterial')
    material.node_tree.links.new(blackbody.outputs['Color'], emission.inputs['Color'])
    material.node_tree.links.new(emission.outputs['Emission'], output.inputs['Surface'])
    mesh.materials.append(material)
    with tempfile.TemporaryDirectory() as folder:
        for temperature in sorted(set(temperatures)):
            blackbody.inputs['Temperature'].default_value = temperature
            path = os.path.join(folder, f'{int(temperature)}.exr')
            probe.render.filepath = path
            bpy.ops.render.render(write_still=True, scene=probe.name)
            image = bpy.data.images.load(path)
            pixels = np.array(image.pixels[:]).reshape(-1, 4)
            colors[temperature] = tuple(float(c) for c in pixels[:, :3].mean(axis=0))
            bpy.data.images.remove(image)
            print(f'EXPORT blackbody {temperature:.0f} K: {colors[temperature]}')
    bpy.data.scenes.remove(probe)
    return colors


def principled(material):
    return next((n for n in material.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)


def convert_emission(material, blackbody):
    """Emission in nits for the cooker: a Blackbody color baked in as a constant, the strength times 100. An image
    texture stays linked: glTF writes it as the emissive texture, and the cooker averages it over each emitter triangle
    for light sampling (the design notes, "Textured emitters")."""
    node = principled(material)
    if node is None:
        return
    color_input = node.inputs['Emission Color']
    strength_input = node.inputs['Emission Strength']
    if color_input.is_linked and color_input.links[0].from_node.bl_idname == 'ShaderNodeTexImage':
        print(f'EXPORT {material.name}: textured emission ({color_input.links[0].from_node.image.name})')
    elif color_input.is_linked:
        source = color_input.links[0].from_node
        if source.bl_idname != 'ShaderNodeBlackbody':
            fail(f'{material.name}: its emission color comes from a {source.bl_idname}, which the export can\'t bake')
        color = blackbody[source.inputs['Temperature'].default_value]
        material.node_tree.links.remove(color_input.links[0])
        color_input.default_value = (*color, 1.0)
    if strength_input.is_linked:
        fail(f'{material.name}: a linked emission strength can\'t be exported')
    strength_input.default_value *= NITS_PER_UNIT


# --- Single-purpose shader nodes, as the Principled BSDF glTF carries ---

def surface_shader(material):
    """The node feeding the active material output's Surface, and that output."""
    outputs = [n for n in material.node_tree.nodes if n.bl_idname == 'ShaderNodeOutputMaterial']
    output = next((n for n in outputs if n.is_active_output), outputs[0] if outputs else None)
    if output is None or not output.inputs['Surface'].is_linked:
        return None, output
    return output.inputs['Surface'].links[0].from_node, output


def carry_input(tree, source, target):
    """An input of the old node onto the new node's: its link, or its value."""
    if source.is_linked:
        tree.links.new(source.links[0].from_socket, target)
    else:
        target.default_value = source.default_value


def convert_surface_shaders(material):
    """Glass, Glossy, Diffuse and Emission BSDFs become a Principled BSDF, which glTF's exporter reads: Glass as full
    transmission at its IOR (KHR_materials_transmission, KHR_materials_ior), Glossy as a metal, Diffuse with its
    specular off (KHR_materials_specular), Emission as an emissive black surface. Any other surface is reported."""
    node, output = surface_shader(material)
    if node is None or node.bl_idname == 'ShaderNodeBsdfPrincipled':
        return
    tree = material.node_tree
    kind = node.bl_idname
    if kind not in ('ShaderNodeBsdfGlass', 'ShaderNodeBsdfGlossy', 'ShaderNodeBsdfAnisotropic', 'ShaderNodeBsdfDiffuse',
                    'ShaderNodeEmission'):
        print(f'EXPORT WARNING {material.name}: its surface is a {kind}, which glTF can\'t carry; it exports as a '
              'default material. Use a Principled, Glass, Glossy, Diffuse or Emission BSDF.', flush=True)
        return
    principled_node = tree.nodes.new('ShaderNodeBsdfPrincipled')
    inputs = principled_node.inputs
    if kind == 'ShaderNodeEmission':
        inputs['Base Color'].default_value = (0.0, 0.0, 0.0, 1.0)
        inputs['Specular IOR Level'].default_value = 0.0
        carry_input(tree, node.inputs['Color'], inputs['Emission Color'])
        carry_input(tree, node.inputs['Strength'], inputs['Emission Strength'])
    else:
        carry_input(tree, node.inputs['Color'], inputs['Base Color'])
        carry_input(tree, node.inputs['Normal'], inputs['Normal'])
        if kind == 'ShaderNodeBsdfDiffuse':
            inputs['Roughness'].default_value = 1.0
            inputs['Specular IOR Level'].default_value = 0.0
        else:
            carry_input(tree, node.inputs['Roughness'], inputs['Roughness'])
        if kind == 'ShaderNodeBsdfGlass':
            carry_input(tree, node.inputs['IOR'], inputs['IOR'])
            inputs['Transmission Weight'].default_value = 1.0
            film = node.inputs.get('Thin Film Thickness')
            if film is not None and (film.is_linked or film.default_value > 0.0):
                print(f'EXPORT WARNING {material.name}: its thin film is left out (glTF\'s exporter doesn\'t write '
                      'it from a Glass BSDF)', flush=True)
        elif kind != 'ShaderNodeBsdfDiffuse':
            inputs['Metallic'].default_value = 1.0
    tree.links.new(principled_node.outputs['BSDF'], output.inputs['Surface'])
    print(f'EXPORT {material.name}: {kind} converted to a Principled BSDF')


def principled_glass(material):
    """A Principled BSDF's dispersion as KHR_materials_dispersion gives it, 20 / Abbe number, and its Thin Wall.
    Blender 5.3's inputs are OpenPBR's: an Abbe number and a scale, whose effective Abbe number is their quotient
    (OpenPBR 1.1, "Dispersion"), so the glTF value is 20 * scale / Abbe. A linked input exports as no dispersion."""
    node, _ = surface_shader(material)
    if node is None or node.bl_idname != 'ShaderNodeBsdfPrincipled':
        return 0.0, False
    scale = node.inputs.get('Transmission Dispersion Scale')
    abbe = node.inputs.get('Transmission Dispersion Abbe Number')
    thin = node.inputs.get('Thin Wall')
    thin_wall = thin is not None and not thin.is_linked and bool(thin.default_value)
    if scale is None or abbe is None or (not scale.is_linked and scale.default_value == 0.0):
        return 0.0, thin_wall
    if scale.is_linked or abbe.is_linked:
        print(f'EXPORT WARNING {material.name}: its dispersion inputs are linked; exported without dispersion',
              flush=True)
        return 0.0, thin_wall
    if abbe.default_value <= 0.0:
        print(f'EXPORT WARNING {material.name}: Abbe number {abbe.default_value} isn\'t positive; no dispersion',
              flush=True)
        return 0.0, thin_wall
    return 20.0 * scale.default_value / abbe.default_value, thin_wall


def volume_absorption(material):
    """Solid glass's Volume Absorption as KHR_materials_volume's attenuation (color, distance), or None. Cycles'
    absorption coefficient is density * (1 - color) per unit (kernel/svm/closure.h, CLOSURE_VOLUME_ABSORPTION_ID), and
    glTF's is -ln(attenuation color) / attenuation distance, so distance 1 / density and color exp(-(1 - color)) give
    the same coefficient per channel. Blender's units are meters here (the scene's unit scale is checked)."""
    _, output = surface_shader(material)
    if output is None or not output.inputs['Volume'].is_linked:
        return None
    node = output.inputs['Volume'].links[0].from_node
    if node.bl_idname != 'ShaderNodeVolumeAbsorption':
        print(f'EXPORT WARNING {material.name}: its volume is a {node.bl_idname}; only Volume Absorption is exported '
              "(as KHR_materials_volume's attenuation)", flush=True)
        return None
    color = node.inputs['Color']
    density = node.inputs['Density']
    if color.is_linked or density.is_linked:
        print(f'EXPORT WARNING {material.name}: its Volume Absorption inputs are linked; exported without absorption',
              flush=True)
        return None
    if density.default_value <= 0.0:
        return None
    attenuation = [math.exp(-(1.0 - min(max(c, 0.0), 1.0))) for c in color.default_value[:3]]
    return attenuation, 1.0 / density.default_value


def realize_non_meshes():
    """Text, curve, surface and metaball objects become meshes, as Blender renders them (their modifiers, bevel and
    extrusion applied), keeping their name, parent, transform, collections, materials and custom properties."""
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in [o for o in scene.objects if o.type in ('FONT', 'CURVE', 'SURFACE', 'META')]:
        mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                               depsgraph=depsgraph)
        name = obj.name
        if not mesh.polygons:
            print(f'EXPORT left out, no surface (a curve without bevel or extrusion): {name}')
            bpy.data.meshes.remove(mesh)
            bpy.data.objects.remove(obj)
            continue
        if obj.animation_data and obj.animation_data.action:
            print(f'EXPORT WARNING {name}: its animation is left out when it becomes a mesh', flush=True)
        obj.name = name + '.source'
        replacement = bpy.data.objects.new(name, mesh)
        for collection in obj.users_collection:
            collection.objects.link(replacement)
        replacement.parent = obj.parent
        replacement.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
        replacement.matrix_basis = obj.matrix_basis.copy()
        for key in obj.keys():
            replacement[key] = obj[key]
        for child in obj.children:
            child.parent = replacement
        bpy.data.objects.remove(obj)
        print(f'EXPORT {name}: realized as a mesh, {len(mesh.polygons)} faces')


# --- Area lights to light-only quads ---

def light_node_emission(light, blackbody):
    """What a light's own node tree multiplies its power by: the Emission node at its output, color times strength
    (the Backrooms' lights: a 3700 K Blackbody at strength 6 or 7). tools/blender/calibrate_cycles.py's "nodes" render
    measured Cycles this way: 5.9975 times the plain light's floor at strength 6, in the Blackbody's color."""
    data = light.data
    if not data.use_nodes or data.node_tree is None:
        return (1.0, 1.0, 1.0), 1.0
    output = next((n for n in data.node_tree.nodes if n.bl_idname == 'ShaderNodeOutputLight' and n.is_active_output),
                  None) or next((n for n in data.node_tree.nodes if n.bl_idname == 'ShaderNodeOutputLight'), None)
    if output is None or not output.inputs['Surface'].is_linked:
        return (1.0, 1.0, 1.0), 1.0
    emission = output.inputs['Surface'].links[0].from_node
    if emission.bl_idname != 'ShaderNodeEmission':
        fail(f'{light.name}: its light output reads a {emission.bl_idname}, which the export cannot bake')
    color_input = emission.inputs['Color']
    if color_input.is_linked:
        source = color_input.links[0].from_node
        if source.bl_idname != 'ShaderNodeBlackbody' or source.inputs['Temperature'].is_linked:
            fail(f'{light.name}: its emission color comes from a {source.bl_idname}, which the export cannot bake')
        color = blackbody[source.inputs['Temperature'].default_value]
    else:
        color = tuple(color_input.default_value[:3])
    if emission.inputs['Strength'].is_linked:
        fail(f'{light.name}: a linked emission strength cannot be exported')
    return color, emission.inputs['Strength'].default_value


def light_only_material(light, blackbody):
    """One-sided emission of radiance P / (pi A) times the light's color (its temperature's, if it uses one) times its
    node tree's emission, in nits."""
    data = light.data
    width = data.size
    height = data.size if data.shape in {'SQUARE', 'DISK'} else data.size_y
    if data.shape in {'DISK', 'ELLIPSE'}:
        fail(f'{light.name}: {data.shape} area lights aren\'t converted (only squares and rectangles)')
    if abs(data.spread - math.pi) > 1e-4:
        fail(f'{light.name}: a spread of {math.degrees(data.spread):.1f} degrees has no light-only equivalent')
    node_color, node_strength = light_node_emission(light, blackbody)
    base = tuple(data.temperature_color) if data.use_temperature else (1.0, 1.0, 1.0)
    color = tuple(c * t * n for c, t, n in zip(data.color, base, node_color))
    radiance = data.energy * node_strength / (math.pi * width * height)
    name = f'light-only {data.energy * node_strength:g} W {width:g} x {height:g} m {tuple(round(c, 4) for c in color)}'
    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        node = principled(material)
        node.inputs['Base Color'].default_value = (0.0, 0.0, 0.0, 1.0)
        node.inputs['Roughness'].default_value = 1.0
        node.inputs['Specular IOR Level'].default_value = 0.0
        node.inputs['Emission Color'].default_value = (*color, 1.0)
        node.inputs['Emission Strength'].default_value = radiance * NITS_PER_UNIT
        material['lightOnly'] = True
        # An area light shines from one face. Without this the glTF says doubleSided, and the quad lights the fixture and
        # the ceiling behind it too.
        material.use_backface_culling = True
    return material, width, height


def convert_area_light(light, collection_of, blackbody):
    material, width, height = light_only_material(light, blackbody)
    w, h = width / 2, height / 2
    # Wound clockwise seen from +Z, so the face's normal is the light's -Z: it emits where the light shines.
    mesh = bpy.data.meshes.new(f'{light.name} quad')
    mesh.from_pydata([(-w, -h, 0.0), (-w, h, 0.0), (w, h, 0.0), (w, -h, 0.0)], [], [(0, 1, 2, 3)])
    mesh.materials.append(material)
    quad = bpy.data.objects.new(f'{light.name} light-only', mesh)
    quad.matrix_world = light.matrix_world.copy()
    for collection in light.users_collection:
        collection.objects.link(quad)
    if collection_of(light) == LIGHT_GROUP_COLLECTION:
        quad['lightGroup'] = LIGHT_GROUP
    normal = (quad.matrix_world.to_3x3() @ mesh.polygons[0].normal).normalized()
    shine = (light.matrix_world.to_3x3() @ mathutils.Vector((0.0, 0.0, -1.0))).normalized()
    if normal.dot(shine) < 0.999:
        fail(f'{light.name}: its quad faces {tuple(normal)}, not along the light {tuple(shine)}')
    bpy.data.objects.remove(light)


# --- Object coordinates to UVs ---

def box_uv(mapped, normal):
    """The UV Cycles' BOX projection reads (blend 0) at a point on a face with this object-space normal: the axis the
    normal points along most picks the plane, mirrored on three sides so no side shows the image flipped. Cycles,
    intern/cycles/kernel/svm/image.h, svm_node_tex_image_box (ties fall to the earlier axis, as there)."""
    n = [abs(c) for c in normal]
    if n[0] >= n[1] and n[0] >= n[2]:
        return (1.0 - mapped.y if normal.x < 0.0 else mapped.y, mapped.z)
    if n[1] >= n[2]:
        return (1.0 - mapped.x if normal.y > 0.0 else mapped.x, mapped.z)
    return (1.0 - mapped.y if normal.z > 0.0 else mapped.y, mapped.x)


def object_coordinate_materials():
    """The materials in use whose Texture Coordinate node feeds its Object output to a Mapping node."""
    used = {s.material for o in bpy.data.objects if o.type == 'MESH' for s in o.material_slots if s.material}
    return [m for m in bpy.data.materials if m in used and m.use_nodes and any(
        link.from_node.bl_idname == 'ShaderNodeTexCoord' and link.from_socket.name == 'Object'
        and link.to_node.bl_idname == 'ShaderNodeMapping' for link in m.node_tree.links)]


def bake_object_uvs(material_name):
    """Writes the UVs an Object-coordinate lookup through a Mapping node gives, FLAT or BOX projected (BOX with blend
    0: one image per face, which a UV map can hold; chosen over triplanar shading, which reads three times), into the UV
    map of every mesh object using `material_name`, for that material's faces, each in its own object space (as Object
    coordinates are), and rewires the material to read the UV map."""
    material = bpy.data.materials[material_name]
    nodes = material.node_tree.nodes
    coords = next(n for n in nodes if n.bl_idname == 'ShaderNodeTexCoord')
    mapping = next(n for n in nodes if n.bl_idname == 'ShaderNodeMapping')
    if not any(link.from_socket.name == 'Object' for link in mapping.inputs['Vector'].links):
        fail(f'{material_name}: its Mapping node doesn\'t read Object coordinates')
    images = [n for n in nodes if n.bl_idname == 'ShaderNodeTexImage']
    projection = images[0].projection
    for image_node in images:
        if image_node.projection != projection:
            fail(f'{material_name}: {image_node.image.name} uses {image_node.projection} projection and '
                 f'{images[0].image.name} {projection}: one projection per material')
        if projection == 'BOX' and image_node.projection_blend != 0.0:
            fail(f'{material_name}: {image_node.image.name} blends its BOX projection, which a UV map cannot hold')
    if projection not in ('FLAT', 'BOX'):
        fail(f'{material_name}: {projection} projection is not handled')
    location = mathutils.Vector(mapping.inputs['Location'].default_value)
    rotation = mathutils.Euler(mapping.inputs['Rotation'].default_value).to_matrix()
    scale = mathutils.Vector(mapping.inputs['Scale'].default_value)

    def transform(point):
        if mapping.vector_type == 'TEXTURE':  # POINT's inverse: location, then rotation, then scale undone
            return mathutils.Vector([c / s for c, s in zip(rotation.inverted() @ (point - location), scale)])
        if mapping.vector_type == 'POINT':
            return rotation @ mathutils.Vector([c * s for c, s in zip(point, scale)]) + location
        fail(f'{material_name}: Mapping type {mapping.vector_type} isn\'t handled')

    users = [o for o in bpy.data.objects
             if o.type == 'MESH' and any(s.material == material for s in o.material_slots)]
    if len({o.data.name for o in users}) != len(users):
        fail(f'{material_name}: objects sharing a mesh would need one UV map per object')
    # Modifiers applied first (MetalSuzanne's subdivision): Cycles projects the subdivided surface, and subdividing
    # projected UVs afterwards would smear them across the projection's seams.
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in users:
        if obj.modifiers:
            mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                                   depsgraph=depsgraph)
            obj.modifiers.clear()
            obj.data = mesh
    counts = []
    for obj in users:
        mesh = obj.data
        slots = {i for i, s in enumerate(obj.material_slots) if s.material == material}
        uv_layer = mesh.uv_layers.active or mesh.uv_layers.new(name='UVMap')
        count = 0
        for polygon in mesh.polygons:
            if polygon.material_index not in slots:
                continue
            for loop_index in polygon.loop_indices:
                point = mesh.vertices[mesh.loops[loop_index].vertex_index].co
                mapped = transform(mathutils.Vector(point))
                # Cycles picks BOX's side by the shading normal; on these flat faces that is the face's normal.
                uv_layer.data[loop_index].uv = (mapped.x, mapped.y) if projection == 'FLAT' else box_uv(
                    mapped, polygon.normal)
            count += 1
        counts.append(f'{count} faces of {obj.name}')
    # The images now read the UV map directly.
    for link in list(mapping.inputs['Vector'].links):
        material.node_tree.links.remove(link)
    material.node_tree.links.new(coords.outputs['UV'], mapping.inputs['Vector'])
    mapping.vector_type = 'POINT'
    mapping.inputs['Location'].default_value = (0.0, 0.0, 0.0)
    mapping.inputs['Rotation'].default_value = (0.0, 0.0, 0.0)
    mapping.inputs['Scale'].default_value = (1.0, 1.0, 1.0)
    for image_node in images:
        image_node.projection = 'FLAT'
    print(f'EXPORT {material_name}: object-coordinate {projection} UVs on {", ".join(counts)}')


# --- Procedural roughness baked into maps ---

def bake_procedural_roughness(out_dir, material_name, size):
    """Bakes the roughness the material's nodes compute (Cycles' ROUGHNESS bake pass) into a map per object using it,
    through each object's active UV map, and gives each object its own copy of the material reading that map. One map
    per object, not per material: an unlinked noise vector reads Generated coordinates, which are each object's own
    bounding box, so the objects sharing the material show different patterns."""
    material = bpy.data.materials[material_name]
    bsdf = principled(material)
    if not bsdf.inputs['Roughness'].is_linked:
        fail(f'{material_name}: its roughness is a constant, nothing to bake')
    users = [o for o in bpy.data.objects
             if o.type == 'MESH' and any(s.material == material for s in o.material_slots)]
    if not users:
        fail(f'{material_name}: no object uses it')
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = BAKE_SAMPLES
    for obj in users:
        if not obj.data.uv_layers.active:
            fail(f"{obj.name}: no UV map to bake {material_name}'s roughness into")
        if obj.data.users > 1:
            fail(f"{obj.name}: its mesh is shared, so its UVs can't hold its own bake")
        copy = material.copy()
        copy.name = f'{material_name}_{obj.name}'
        for slot in obj.material_slots:
            if slot.material == material:
                slot.material = copy
        nodes = copy.node_tree.nodes
        image = bpy.data.images.new(f'{copy.name}_Roughness', size, size, alpha=False, float_buffer=False)
        image.colorspace_settings.name = 'Non-Color'
        target = nodes.new('ShaderNodeTexImage')
        target.image = image
        target.interpolation = 'Linear'
        for node in nodes:
            node.select = False
        target.select = True
        nodes.active = target
        for other in bpy.context.view_layer.objects:
            other.select_set(False)
        obj.hide_set(False)
        obj.hide_render = False
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.bake(type='ROUGHNESS', margin=BAKE_MARGIN, use_clear=True, target='IMAGE_TEXTURES')
        # glTF's metallicRoughness map reads roughness from green and metallic from blue: the bake's gray goes into
        # green, and the material's constant metallic into blue (else the exporter's direct reference would read the
        # roughness as metallic too).
        copy_principled = next(n for n in nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')
        if copy_principled.inputs['Metallic'].is_linked:
            fail(f'{material_name}: a linked metallic would need its own bake')
        metallic = copy_principled.inputs['Metallic'].default_value
        pixels = np.array(image.pixels[:], dtype=np.float32).reshape(-1, 4)
        roughness = pixels[:, 0].copy()
        baked = roughness[roughness > 0.0]  # the cleared background is 0; the ramp's lowest roughness is 1 step above
        packed = np.stack([roughness, roughness, np.full_like(roughness, metallic), np.ones_like(roughness)], axis=1)
        image.pixels.foreach_set(packed.ravel())
        image.filepath_raw = os.path.join(out_dir, 'textures', f'{image.name}.png')
        image.file_format = 'PNG'
        image.save()
        # The map replaces the procedural chain, which the exporter would drop: green into roughness, blue into
        # metallic, as the glTF importer wires it.
        source = copy_principled.inputs['Roughness'].links[0].from_node
        separate = nodes.new('ShaderNodeSeparateColor')
        copy.node_tree.links.new(target.outputs['Color'], separate.inputs['Color'])
        copy.node_tree.links.new(separate.outputs['Green'], copy_principled.inputs['Roughness'])
        copy.node_tree.links.new(separate.outputs['Blue'], copy_principled.inputs['Metallic'])
        chain = [source]
        while chain:
            node = chain.pop()
            for socket in node.inputs:
                chain.extend(link.from_node for link in socket.links)
            if node not in (target, separate):
                nodes.remove(node)
        print(f'EXPORT {obj.name}: roughness baked to {image.name} ({size}x{size}, {baked.size / roughness.size:.0%} '
              f'covered), min {baked.min():.3f}, mean {baked.mean():.3f}, max {baked.max():.3f}; metallic {metallic}')
    obj_names = ', '.join(o.name for o in users)
    print(f'EXPORT {material_name}: one copy per object ({obj_names})')


# --- Color mixes baked into images ---

def rgb_to_hsv(rgb):
    """Cycles' rgb_to_hsv (intern/cycles/util/color.h), over arrays of colors."""
    cmax, cmin = rgb.max(axis=-1), rgb.min(axis=-1)
    delta = cmax - cmin
    s = np.where(cmax != 0.0, delta / np.where(cmax != 0.0, cmax, 1.0), 0.0)
    safe = np.where(delta != 0.0, delta, 1.0)[..., None]
    c = (cmax[..., None] - rgb) / safe
    h = np.where(rgb[..., 0] == cmax, c[..., 2] - c[..., 1],
                 np.where(rgb[..., 1] == cmax, 2.0 + c[..., 0] - c[..., 2], 4.0 + c[..., 1] - c[..., 0])) / 6.0
    h = np.where(h < 0.0, h + 1.0, h)
    h = np.where(s != 0.0, h, 0.0)
    return np.stack([h, s, cmax], axis=-1)


def hsv_to_rgb(hsv):
    """Cycles' hsv_to_rgb (intern/cycles/util/color.h), over arrays of colors."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    h = np.where(h == 1.0, 0.0, h) * 6.0
    i = np.floor(h)
    f = h - i
    p, q, t = v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f))
    choices = [np.stack(c, axis=-1) for c in ((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))]
    rgb = np.select([(i == k)[..., None] for k in range(5)], choices[:5], choices[5])
    return np.where((s == 0.0)[..., None], np.stack([v, v, v], axis=-1), rgb)


def bake_color_mixes(out_dir, material_names):
    """A Mix node feeding a Principled base color, with a constant factor, becomes one image: glTF has no mix.
    - COLOR, a constant on A and an image on B: keeps A's value and takes B's hue and saturation, mixed in by the
      factor, as Cycles' svm_mix_color does (intern/cycles/kernel/svm/mix.h): where B has no saturation, A is kept.
    - MIX, an image on one side and a constant on the other: (1 - factor) A + factor B (svm_mix_blend).
    Evaluated per texel in linear light, as the shader would; written 8-bit sRGB. Anything else fails."""
    for material in (bpy.data.materials[name] for name in material_names):
        node = principled(material)
        mix = node.inputs['Base Color'].links[0].from_node if node.inputs['Base Color'].is_linked else None
        if mix is None or mix.bl_idname != 'ShaderNodeMix':
            fail(f'{material.name}: its base color does not come from a Mix node')
        a = next(i for i in mix.inputs if i.name == 'A' and i.type == 'RGBA')
        b = next(i for i in mix.inputs if i.name == 'B' and i.type == 'RGBA')
        if mix.data_type != 'RGBA' or mix.clamp_result or mix.inputs['Factor'].is_linked or a.is_linked == b.is_linked:
            fail(f'{material.name}: only a mix of a constant and an image by a constant factor is baked')
        image_input, constant = (b, a) if b.is_linked else (a, b)
        if image_input.links[0].from_node.bl_idname != 'ShaderNodeTexImage':
            fail(f'{material.name}: its mix reads {image_input.links[0].from_node.name}, not an image')
        if mix.blend_type == 'COLOR' and image_input is not b:
            fail(f'{material.name}: a COLOR mix is baked with the constant on A and the image on B')
        if mix.blend_type not in ('COLOR', 'MIX'):
            fail(f'{material.name}: a {mix.blend_type} mix is not handled')
        source_node = image_input.links[0].from_node
        blend = mix.blend_type  # read before the node is removed
        image = source_node.image
        if image.colorspace_settings.name != 'sRGB':
            fail(f'{material.name}: {image.name} is {image.colorspace_settings.name}, not sRGB')
        width, height = image.size
        pixels = np.empty(width * height * 4, np.float32)
        image.pixels.foreach_get(pixels)  # an 8-bit sRGB image hands back its stored, encoded values
        texels = srgb_to_linear(pixels.reshape(-1, 4)[:, :3].astype(np.float64))
        color = np.array(constant.default_value[:3], np.float64)
        factor = min(max(mix.inputs['Factor'].default_value, 0.0), 1.0) if mix.clamp_factor else             mix.inputs['Factor'].default_value
        if mix.blend_type == 'MIX':
            color_a, color_b = (color, texels) if image_input is b else (texels, color)
            out = (1.0 - factor) * color_a + factor * color_b
        else:
            hsv_b = rgb_to_hsv(texels)
            hsv = np.broadcast_to(rgb_to_hsv(color), hsv_b.shape).copy()
            hsv[:, 0], hsv[:, 1] = hsv_b[:, 0], hsv_b[:, 1]
            blended = color + factor * (hsv_to_rgb(hsv) - color)
            out = np.where((hsv_b[:, 1] != 0.0)[:, None], blended, color)
        name = f'{material.name}_BaseColor_baked'
        baked = bpy.data.images.new(name, width, height, alpha=True, float_buffer=False)
        baked.colorspace_settings.name = 'sRGB'
        rgba = np.concatenate([linear_to_srgb(out), np.ones((out.shape[0], 1))], axis=1)
        baked.pixels.foreach_set(rgba.astype(np.float32).ravel())  # a slice assignment takes minutes at 4K
        baked.filepath_raw = os.path.join(out_dir, 'textures', f'{name}.png')
        baked.file_format = 'PNG'
        baked.save()
        source_node.image = baked
        material.node_tree.links.remove(node.inputs['Base Color'].links[0])
        material.node_tree.links.new(source_node.outputs['Color'], node.inputs['Base Color'])
        material.node_tree.nodes.remove(mix)
        mean = out.mean(axis=0)
        print(f'EXPORT {material.name}: {blend} mix of {tuple(round(float(c), 3) for c in color)} and '
              f'{image.name} at {factor:.2f} baked to {name} (mean linear {tuple(round(float(c), 3) for c in mean)})')


# --- Roughness ramps baked into images ---

def bake_roughness_ramps(out_dir):
    """A Color Ramp between a Non-Color image and a Principled roughness becomes one image: glTF has no ramp. Each
    texel goes through the ramp as Cycles' svm_node_rgb_ramp does (intern/cycles/kernel/svm/ramp.h): the factor is the
    image color's luminance, the ramp's output color goes to gray by the same weights. Only LINEAR and CONSTANT ramps in
    RGB are handled; Cycles reads a 256-entry table of the ramp, which this matches to well under one 8-bit step for a
    linear ramp. Written 8-bit, read by the exporter as the roughness map."""
    weights = np.array((0.2126, 0.7152, 0.0722))  # Blender's default OCIO config: linear Rec.709 luminance
    for material in bpy.data.materials:
        if material.users == 0 or not material.node_tree:
            continue
        node = next((n for n in material.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)
        if node is None or not node.inputs['Roughness'].is_linked:
            continue
        ramp = node.inputs['Roughness'].links[0].from_node
        if ramp.bl_idname != 'ShaderNodeValToRGB' or material.name == BRUSHED_METAL:  # averaged by procedural_materials
            continue
        if not ramp.inputs['Fac'].is_linked or ramp.inputs['Fac'].links[0].from_node.bl_idname != 'ShaderNodeTexImage':
            fail(f'{material.name}: its roughness ramp reads something other than an image')
        if ramp.color_ramp.color_mode != 'RGB' or ramp.color_ramp.interpolation not in ('LINEAR', 'CONSTANT'):
            fail(f'{material.name}: a {ramp.color_ramp.color_mode} {ramp.color_ramp.interpolation} ramp is not handled')
        source_node = ramp.inputs['Fac'].links[0].from_node
        image = source_node.image
        if image.colorspace_settings.name != 'Non-Color':
            fail(f'{material.name}: {image.name} is {image.colorspace_settings.name}, not Non-Color')
        width, height = image.size
        pixels = np.empty(width * height * 4, np.float32)
        image.pixels.foreach_get(pixels)
        factor = np.clip(pixels.reshape(-1, 4)[:, :3].astype(np.float64) @ weights, 0.0, 1.0)
        positions = np.array([e.position for e in ramp.color_ramp.elements])
        grays = np.array([np.dot(e.color[:3], weights) for e in ramp.color_ramp.elements])
        if ramp.color_ramp.interpolation == 'LINEAR':
            out = np.interp(factor, positions, grays)  # flat beyond the first and last stops, as Cycles' ramp
        else:
            out = grays[np.clip(np.searchsorted(positions, factor, side='right') - 1, 0, len(grays) - 1)]
        name = f'{material.name}_Roughness_baked'
        baked = bpy.data.images.new(name, width, height, alpha=False, float_buffer=False)
        baked.colorspace_settings.name = 'Non-Color'
        rgba = np.concatenate([np.repeat(out[:, None], 3, axis=1), np.ones((out.shape[0], 1))], axis=1)
        baked.pixels.foreach_set(rgba.astype(np.float32).ravel())
        baked.filepath_raw = os.path.join(out_dir, 'textures', f'{name}.png')
        baked.file_format = 'PNG'
        baked.save()
        source_node.image = baked
        material.node_tree.links.remove(node.inputs['Roughness'].links[0])
        material.node_tree.links.new(source_node.outputs['Color'], node.inputs['Roughness'])
        material.node_tree.nodes.remove(ramp)
        print(f'EXPORT {material.name}: roughness ramp over {image.name} baked to {name} (source mean '
              f'{factor.mean():.3f}; roughness min {out.min():.3f}, mean {out.mean():.3f}, max {out.max():.3f})')


# --- Procedural materials as their averages ---

FLAKE_PAINT = 'ClearCoatRed'
BRUSHED_METAL = 'AnisotropicMetal'
BRUSHED_METAL_EXPORTED = 'CalabiYauMetal'
BRUSHED_METAL_BAKE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'assets',
                                                   'backrooms', 'brushed'))


def average_input(node, name):
    """A Principled input's value, or its average where noise drives it, through a Color Ramp or not: Blender's
    normalized noise averages 0.5."""
    socket = node.inputs[name]
    if not socket.is_linked:
        return socket.default_value
    source = socket.links[0].from_node
    if source.bl_idname == 'ShaderNodeTexNoise':
        return 0.5
    if (source.bl_idname == 'ShaderNodeValToRGB' and source.inputs['Fac'].is_linked and
            source.inputs['Fac'].links[0].from_node.bl_idname == 'ShaderNodeTexNoise'):
        return source.color_ramp.evaluate(0.5)[0]
    fail(f'{name}: expected a value or a noise, not {source.bl_idname}')


def gltf_anisotropy(anisotropic, roughness):
    """KHR_materials_anisotropy's (roughness, strength) for the lobe Cycles draws. Cycles divides and multiplies alpha
    by sqrt(1 - 0.9 anisotropic); glTF's roughness is the narrow side's, and its strength widens the other to
    mix(alpha, 1, strength^2).
    Source: Cycles, svm_node_closure_principled; Khronos, KHR_materials_anisotropy, "Implementation"."""
    aspect = math.sqrt(1.0 - 0.9 * anisotropic)
    narrow, wide = roughness ** 2 * aspect, min(roughness ** 2 / aspect, 1.0)
    return math.sqrt(narrow), math.sqrt((wide - narrow) / (1.0 - narrow))


def procedural_materials():
    """The two materials' factors, read off their nodes: {glTF name: (base color, metallic, roughness, anisotropy
    strength or None)}. The paint's color is the mean of the two reds it mixes."""
    found = {}
    material = bpy.data.materials.get(FLAKE_PAINT)
    if material is not None and material.users > 0:
        node = principled(material)
        reds = [n.outputs['Color'].default_value for n in material.node_tree.nodes if n.bl_idname == 'ShaderNodeRGB']
        if len(reds) != 2:
            fail(f'{FLAKE_PAINT}: expected two RGB nodes')
        color = [(a + b) / 2.0 for a, b in zip(reds[0][:3], reds[1][:3])]
        found[FLAKE_PAINT] = (color, average_input(node, 'Metallic'), average_input(node, 'Roughness'), None)
    material = bpy.data.materials.get(BRUSHED_METAL)
    if material is not None:
        node = principled(material)
        roughness, strength = gltf_anisotropy(average_input(node, 'Anisotropic'), average_input(node, 'Roughness'))
        color = list(node.inputs['Base Color'].default_value[:3])
        found[BRUSHED_METAL_EXPORTED] = (color, average_input(node, 'Metallic'), roughness, strength)
    return found


def brushed_metal_maps(document, material, anisotropic):
    """Gives CalabiYauMetal its baked color and roughness: glTF's roughness, the narrow side's (gltf_anisotropy), in G
    over a factor that uses the 8 bits. The strength is the mean roughness's: the map moves it little about that."""
    source = bpy.data.images.load(os.path.join(BRUSHED_METAL_BAKE, 'BrushedMetalRoughness.png'))
    source.colorspace_settings.name = 'Non-Color'
    width, height = source.size
    pixels = np.empty(width * height * 4, np.float32)
    source.pixels.foreach_get(pixels)
    pixels = pixels.reshape(height, width, 4)
    mean, strength = gltf_anisotropy(anisotropic, float(pixels[..., 0].mean(dtype=np.float64)))
    narrow = pixels[..., 0] * (1.0 - 0.9 * anisotropic) ** 0.25
    factor = math.ceil(float(narrow.max()) * 100.0) / 100.0
    pixels[..., 0], pixels[..., 1], pixels[..., 2] = 1.0, narrow / factor, 1.0
    image = bpy.data.images.new('CalabiYauMetal_Roughness', width, height, alpha=False)
    image.colorspace_settings.name = 'Non-Color'
    image.pixels.foreach_set(pixels.ravel())
    image.filepath_raw = os.path.join(out_dir, 'textures', 'CalabiYauMetal_Roughness.png')
    image.file_format = 'PNG'
    image.save()
    shutil.copyfile(os.path.join(BRUSHED_METAL_BAKE, 'BrushedMetalColor.png'),
                    os.path.join(out_dir, 'textures', 'CalabiYauMetal_BaseColor.png'))

    def texture(name):
        document['images'].append({'mimeType': 'image/png', 'name': name, 'uri': f'textures/{name}.png'})
        document['textures'].append({'sampler': 0, 'source': len(document['images']) - 1})
        return {'index': len(document['textures']) - 1}

    material['pbrMetallicRoughness'] = {
        'baseColorTexture': texture('CalabiYauMetal_BaseColor'), 'metallicFactor': 1.0, 'roughnessFactor': factor,
        'metallicRoughnessTexture': texture('CalabiYauMetal_Roughness')}
    material['extensions']['KHR_materials_anisotropy']['anisotropyStrength'] = strength
    print(f'EXPORT {BRUSHED_METAL_EXPORTED}: baked, roughness {mean:.3f}, anisotropy {strength:.3f}')


def write_procedural_materials(document, found):
    """Puts procedural_materials' factors into the exported document, adding a material no object wears."""
    for name, (color, metallic, roughness, anisotropy) in found.items():
        material = next((m for m in document['materials'] if m.get('name') == name), None)
        if material is None:
            material = {'name': name, 'doubleSided': True}
            document['materials'].append(material)
        material['pbrMetallicRoughness'] = {'baseColorFactor': [*(float(c) for c in color), 1.0],
                                            'metallicFactor': float(metallic), 'roughnessFactor': float(roughness)}
        material.pop('normalTexture', None)
        if anisotropy is not None:
            material.setdefault('extensions', {})['KHR_materials_anisotropy'] = {
                'anisotropyStrength': float(anisotropy), 'anisotropyRotation': 0.0}
            used = document.setdefault('extensionsUsed', [])
            if 'KHR_materials_anisotropy' not in used:
                used.append('KHR_materials_anisotropy')
        print(f'EXPORT {name}: metallic {metallic:.3f}, roughness {roughness:.3f}, anisotropy {anisotropy}, base color '
              f'{tuple(round(float(c), 4) for c in color)}')
        if name == BRUSHED_METAL_EXPORTED:
            brushed_metal_maps(document, material,
                               average_input(principled(bpy.data.materials[BRUSHED_METAL]), 'Anisotropic'))


# --- The ceiling's tiles: a baked texture and tint variants ---

def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def tile_tints():
    """The tile material's color: HSV (value 1.3) of the image A, then mix(A', A' * 0.825, ramp(random)), then
    mix(that, 0.874, 0.317). That is k(r) * A'' + c with A'' = 1.3 A: not a multiple of one texture. The baked texture
    holds 0.683 * 1.3 A + 0.317 * 0.874 (random 0), and each variant scales it by the ratio of the mean colors at its
    random value, so a tile's mean color is exact and its texture's contrast off by under 4%."""
    material = bpy.data.materials[TILE_MATERIAL]
    nodes = material.node_tree.nodes
    ramp = next(n for n in nodes if n.bl_idname == 'ShaderNodeValToRGB').color_ramp
    hsv = next(n for n in nodes if n.bl_idname == 'ShaderNodeHueSaturation')
    multiply = nodes['Mix.001']
    mix = nodes['Mix']
    value = hsv.inputs['Value'].default_value
    tint_b = multiply.inputs['B'].default_value[0]
    gray = mix.inputs['B'].default_value[0]
    factor = mix.inputs['Factor'].default_value
    image_node = next(n for n in nodes if n.bl_idname == 'ShaderNodeTexImage' and n.image and 'BaseColor' in n.image.name)
    image = image_node.image
    image.reload()
    if image.size[0] == 0:
        fail(f'{image.name}: not found at {bpy.path.abspath(image.filepath)}')
    pixels = np.empty(image.size[0] * image.size[1] * 4, np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(-1, 4)
    # An 8-bit sRGB image's pixels are its stored values; a float buffer (16 bits) holds linear values already.
    encoded = image.colorspace_settings.name == 'sRGB' and not image.is_float
    linear = srgb_to_linear(pixels[:, :3]) if encoded else pixels[:, :3]
    boosted = value * linear
    baked = (1.0 - factor) * boosted + factor * gray
    mean_boosted = float(boosted.mean())
    mean_baked = float(baked.mean())
    out = np.concatenate([linear_to_srgb(baked), pixels[:, 3:4]], axis=1)
    baked_image = bpy.data.images.new('fiber_tiles_BaseColor_baked', image.size[0], image.size[1], alpha=True,
                                      float_buffer=False)
    baked_image.colorspace_settings.name = 'sRGB'
    baked_image.pixels[:] = out.astype(np.float32).ravel()
    os.makedirs(os.path.join(out_dir, 'textures'), exist_ok=True)
    baked_image.filepath_raw = os.path.join(out_dir, 'textures', 'fiber_tiles_BaseColor_baked.png')
    baked_image.file_format = 'PNG'
    baked_image.save()  # 8 bits, the values as given: already sRGB-encoded
    # Variant i stands for the random values of its quantile of the ramp's input.
    variants = []
    for i in range(TINT_VARIANTS):
        r = (i + 0.5) / TINT_VARIANTS
        f = ramp.evaluate(r)[0]
        k = 1.0 - f + f * tint_b
        mean = (1.0 - factor) * k * mean_boosted + factor * gray
        variant = material.copy()
        variant.name = f'{TILE_MATERIAL} tint {i}'
        vnodes = variant.node_tree.nodes
        vimage = next(n for n in vnodes if n.bl_idname == 'ShaderNodeTexImage' and n.image and 'BaseColor' in n.image.name)
        vimage.image = baked_image
        node = principled(variant)
        for link in list(node.inputs['Base Color'].links):
            variant.node_tree.links.remove(link)
        variant.node_tree.links.new(vimage.outputs['Color'], node.inputs['Base Color'])
        for name in ('Mix', 'Mix.001', 'Color Ramp', 'Object Info', 'Hue/Saturation/Value'):
            if name in vnodes:
                vnodes.remove(vnodes[name])
        # glTF's base color is factor times texture: the variant's scale goes into the factor.
        node.inputs['Base Color'].default_value = (mean / mean_baked,) * 3 + (1.0,)
        variant['baseColorScale'] = mean / mean_baked
        variants.append(variant)
        print(f'EXPORT tile tint {i}: random {r:.3f}, ramp {f:.3f}, scale {mean / mean_baked:.4f}')
    return variants


def realize_ceiling(variants):
    """Every geometry-nodes ceiling (an object whose modifiers use an UberCeiling node group, one per room) as linked
    duplicates sharing meshes, each tile one of the tint variants by its instance's random id, and the generator
    objects left out."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    generators = [o for o in bpy.data.objects
                  if any(m.type == 'NODES' and m.node_group and m.node_group.name.startswith(CEILING_NODE_GROUP)
                         for m in o.modifiers)]
    if not generators:
        fail(f'no object uses a {CEILING_NODE_GROUP} node group')
    collection = bpy.data.collections.new('Ceiling (exported)')
    scene.collection.children.link(collection)
    made = {g.name: 0 for g in generators}
    for instance in depsgraph.object_instances:
        if not instance.is_instance or instance.parent is None or instance.parent.original not in generators:
            continue
        source = instance.object.original
        copy = source.copy()  # shares source.data
        copy.matrix_world = instance.matrix_world.copy()
        copy.animation_data_clear()
        copy.modifiers.clear()
        if any(s.material and s.material.name == TILE_MATERIAL for s in copy.material_slots):
            variant = variants[(instance.random_id & 0xFFFFFFFF) % TINT_VARIANTS]
            for slot in copy.material_slots:
                if slot.material and slot.material.name == TILE_MATERIAL:
                    slot.link = 'OBJECT'
                    slot.material = variant
        collection.objects.link(copy)
        made[instance.parent.original.name] += 1
    for name, count in made.items():
        if count == 0:
            fail(f'{name}: its ceiling node group made no instances')
    for generator in generators:
        bpy.data.objects.remove(generator)
    # The generator's source objects (the tile, grid and attachment meshes at the origin) stay out.
    for name in ('1x1_tiles', '1x2_tiles', 'Ceiling', 'UberCeiling'):
        source = bpy.data.collections.get(name)
        if source:
            for obj in list(source.objects):
                bpy.data.objects.remove(obj)
    print(f'EXPORT ceiling: {sum(made.values())} instances ({", ".join(f"{n} {c}" for n, c in made.items())})')


# --- The scene ---

def main():
    collection_of = lambda obj: obj.users_collection[0].name if obj.users_collection else None
    # Before any removal: the view layer's object list holds None for a removed object until it's updated.
    hidden = [o for o in bpy.context.view_layer.objects
              if o is not None and (o.hide_get() or o.hide_viewport or o.hide_render)]
    for obj in hidden:
        print(f'EXPORT left out, hidden in Blender: {obj.name}')
        bpy.data.objects.remove(obj)
    for name in ('HumanRef',):
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name])
    temperatures = []
    for owner in list(bpy.data.materials) + list(bpy.data.lights):
        if owner.node_tree:
            for node in owner.node_tree.nodes:
                if node.bl_idname == 'ShaderNodeBlackbody':
                    temperatures.append(node.inputs['Temperature'].default_value)
    blackbody = blackbody_colors(temperatures)
    realize_non_meshes()
    for material in list(bpy.data.materials):
        if material.users > 0 and material.node_tree:
            convert_surface_shaders(material)
            convert_emission(material, blackbody)
    glass_inputs = {material.name: principled_glass(material) for material in bpy.data.materials
                    if material.users > 0 and material.node_tree}
    glass_volumes = {material.name: volume_absorption(material) for material in bpy.data.materials
                     if material.users > 0 and material.node_tree}
    if any(glass_volumes.values()) and abs(scene.unit_settings.scale_length - 1.0) > 1e-6:
        raise SystemExit(f"EXPORT the scene's unit scale is {scene.unit_settings.scale_length}, not 1: absorption "
                         'distances would be in the wrong units')
    for name in DISPLAY_ONLY_MATERIALS:
        bpy.data.materials[name]['displayOnly'] = True
    for name in RECEIVE_ONLY_MATERIALS:
        bpy.data.materials[name]['receiveOnly'] = True
    for name, roughness in MIRROR_MATERIALS.items():
        bpy.data.materials[name]['mirrorMaxRoughness'] = roughness
    lens = bpy.data.materials[LENS_MATERIAL]
    lens.node_tree.nodes.clear()
    node = lens.node_tree.nodes.new('ShaderNodeBsdfPrincipled')
    node.inputs['Roughness'].default_value = 0.9
    # Its light and reflectance as Cycles renders the glass (bake_troffer_lens.py, decision 0253), in the lens's UVs.
    for name, socket in (('TrofferLensReflectance', 'Base Color'), ('TrofferLensGlow', 'Emission Color')):
        texture = lens.node_tree.nodes.new('ShaderNodeTexImage')
        texture.image = bpy.data.images.load(os.path.join(LENS_BAKE, name + '.png'))
        lens.node_tree.links.new(texture.outputs['Color'], node.inputs[socket])
    node.inputs['Emission Strength'].default_value = LENS_GLOW_UNITS * NITS_PER_UNIT
    output = lens.node_tree.nodes.new('ShaderNodeOutputMaterial')
    lens.node_tree.links.new(node.outputs['BSDF'], output.inputs['Surface'])
    for light in [o for o in bpy.data.objects if o.type == 'LIGHT']:
        if light.data.type != 'AREA':
            fail(f'{light.name}: {light.data.type} lights aren\'t converted')
        convert_area_light(light, collection_of, blackbody)
    for obj in bpy.data.objects:
        if collection_of(obj) == LIGHT_GROUP_COLLECTION and obj.type == 'MESH':
            obj['lightGroup'] = LIGHT_GROUP
    bake_color_mixes(out_dir, ('TexturedPlasterCeiling', 'MetalCubeSphereSuzanne'))  # the tiles' chain is baked by tile_tints
    bake_roughness_ramps(out_dir)
    # Every material reading Object coordinates through a Mapping node, found rather than listed: a new one (the big
    # room's OldWoodenFloor) would otherwise export with its mesh's own UVs.
    for material in object_coordinate_materials():
        bake_object_uvs(material.name)
    for name, size in ROUGHNESS_BAKES.items():
        bake_procedural_roughness(out_dir, name, size)
    procedural = procedural_materials()
    realize_ceiling(tile_tints())
    spawn = bpy.data.objects.get('PlayerSpawnPoint')
    if spawn:
        camera = bpy.data.objects.new('spawn', bpy.data.cameras.new('spawn'))
        camera.location = spawn.matrix_world.translation
        camera.rotation_euler = (math.pi / 2, 0.0, 0.0)  # Blender cameras look down -Z: this looks along +Y
        scene.collection.objects.link(camera)
    # A custom property set on an existing material doesn't tag it, and the exporter reads evaluated copies: without
    # this, Emissive2 left without its displayOnly extra.
    for material in bpy.data.materials:
        material.update_tag()
    bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(
        filepath=os.path.join(out_dir, 'backrooms.gltf'),
        export_format='GLTF_SEPARATE',
        export_texture_dir='textures',
        export_extras=True,
        export_yup=True,
        export_apply=True,
        export_cameras=True,
        export_lights=False,
        export_animations=True,
        # One clip of every assigned action, so the ball and the cube play together (the engine plays one clip per
        # package).
        export_animation_mode='ACTIVE_ACTIONS',
        export_nla_strips_merged_animation_name='backrooms',
        export_materials='EXPORT',
        export_image_format='AUTO',
        use_visible=False,
        use_renderable=True,
    )
    # The exporter takes a textured base color's factor only from a multiply node, so the tint variants' scales go in
    # here, from the extra they carry.
    path = os.path.join(out_dir, 'backrooms.gltf')
    with open(path, encoding='utf-8') as file:
        document = json.load(file)
    for material in document['materials']:
        scale = material.get('extras', {}).get('baseColorScale')
        if scale is not None:
            material.setdefault('pbrMetallicRoughness', {})['baseColorFactor'] = [scale, scale, scale, 1.0]
        # Full transmission through a closed mesh: solid glass. glTF's exporter writes a volume only from its own
        # output node group, so the flag the cooker reads (a thickness above 0) goes in here.
        extensions = material.get('extensions', {})
        # A transmission texture masks where light passes (the smoke detectors', sprinklers' and vents' 'attachments'):
        # not glass throughout, so it stays as the cooker reads it, opaque.
        transmission = extensions.get('KHR_materials_transmission', {})
        dispersion, thin_wall = glass_inputs.get(material.get('name'), (0.0, False))
        if transmission.get('transmissionFactor', 0.0) >= 0.999 and 'transmissionTexture' not in transmission and \
                material.get('name') not in THIN_GLASS_MATERIALS and not thin_wall and \
                'KHR_materials_volume' not in extensions:
            extensions['KHR_materials_volume'] = {'thicknessFactor': 1.0}
            absorption = glass_volumes.get(material.get('name'))
            if absorption is not None:
                extensions['KHR_materials_volume']['attenuationColor'] = absorption[0]
                extensions['KHR_materials_volume']['attenuationDistance'] = absorption[1]
            material['extensions'] = extensions
            used = document.setdefault('extensionsUsed', [])
            if 'KHR_materials_volume' not in used:
                used.append('KHR_materials_volume')
            if dispersion > 0.0:
                extensions['KHR_materials_dispersion'] = {'dispersion': dispersion}
                if 'KHR_materials_dispersion' not in used:
                    used.append('KHR_materials_dispersion')
            volume = extensions['KHR_materials_volume']
            print(f"EXPORT {material.get('name')}: solid glass (IOR "
                  f"{extensions.get('KHR_materials_ior', {}).get('ior', 1.5)}, Abbe number "
                  f"{20.0 / dispersion if dispersion > 0.0 else 'none'}, attenuation "
                  f"{volume.get('attenuationColor', 'none')} over {volume.get('attenuationDistance', 'none')} m)")
        elif dispersion > 0.0:
            print(f"EXPORT WARNING {material.get('name')}: dispersion without solid glass is left out", flush=True)
    write_procedural_materials(document, procedural)
    with open(path, 'w', encoding='utf-8', newline='\n') as file:
        json.dump(document, file, indent=1)
        file.write('\n')
    shrink_textures(os.path.join(out_dir, 'textures'))
    print(f'EXPORT written {out_dir}')


# --- Texture size (8 bits at full resolution) ---

def write_png(path, pixels):
    """An 8-bit PNG of `pixels` (rows top first, 1 or 3 channels of uint8) at zlib level 9, each row under the filter
    whose output has the smallest sum of absolute values as signed bytes (libpng's heuristic). Filtering reads only the
    unfiltered neighbors, so all five filters are whole-image array operations.
    Source: PNG specification (W3C, 2003), section 9, "Filtering"; section 12.8, "Filter selection"."""
    height, width, channels = pixels.shape
    x = pixels.reshape(height, width * channels).astype(np.int16)
    left = np.zeros_like(x)
    left[:, channels:] = x[:, :-channels]
    up = np.zeros_like(x)
    up[1:] = x[:-1]
    upleft = np.zeros_like(x)
    upleft[1:, channels:] = x[:-1, :-channels]
    estimate = left + up - upleft
    pa, pb, pc = np.abs(estimate - left), np.abs(estimate - up), np.abs(estimate - upleft)
    paeth = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, upleft))
    candidates = np.stack([x, x - left, x - up, x - ((left + up) >> 1), x - paeth]) & 0xFF
    signed = np.where(candidates > 127, 256 - candidates, candidates)
    choice = np.argmin(signed.sum(axis=2), axis=0)
    filtered = candidates[choice, np.arange(height)].astype(np.uint8)
    rows = np.concatenate([choice.astype(np.uint8)[:, None], filtered], axis=1)

    def chunk(tag, body):
        return struct.pack('>I', len(body)) + tag + body + struct.pack('>I', zlib.crc32(tag + body) & 0xFFFFFFFF)

    color_type = {1: 0, 3: 2}[channels]
    with open(path, 'wb') as file:
        file.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, color_type, 0, 0, 0)) +
                   chunk(b'IDAT', zlib.compress(rows.tobytes(), 9)) + chunk(b'IEND', b''))


def replace_file(source, target):
    """os.replace, retried for a few seconds: on Windows a file just written can be held briefly by another process
    (a virus scanner, the search indexer), and the rename is then refused (2026-12-04: WinError 5 on one texture)."""
    for attempt in range(20):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.5)


def shrink_textures(folder):
    """Rewrites each exported PNG at 8 bits per channel, at most MAX_TEXTURE_SIZE wide (UberCeiling's tile maps are
    8K): one channel where all three match, no alpha where it's all opaque. The cooker encodes every texture to 8-bit BC formats, so 16-bit sources add bytes
    and nothing the engine shows. Read as Non-Color, so Blender hands back the stored values; a file that wouldn't
    shrink is kept."""
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith('.png'):
            continue
        path = os.path.join(folder, name)
        before = os.path.getsize(path)
        image = bpy.data.images.load(path)
        image.colorspace_settings.name = 'Non-Color'
        width, height = image.size
        values = np.empty(width * height * 4, np.float32)
        image.pixels.foreach_get(values)
        bpy.data.images.remove(image)
        rgba = values.reshape(height, width, 4)[::-1]  # Blender's rows start at the bottom
        if np.any(rgba[..., 3] < 1.0):
            print(f'EXPORT {name}: has alpha; kept as is')
            continue
        rgb = rgba[..., :3]
        resized = False
        if width > MAX_TEXTURE_SIZE:
            # A box filter down to 4K, what the cooker's next mip would be: only the finest level goes.
            factor = width // MAX_TEXTURE_SIZE
            if width % MAX_TEXTURE_SIZE or height % factor:
                fail(f'{name}: {width} x {height} doesn\'t divide down to {MAX_TEXTURE_SIZE}')
            rgb = rgb.reshape(height // factor, factor, width // factor, factor, 3).mean(axis=(1, 3))
            if 'normal' in name.lower():
                vector = rgb * 2.0 - 1.0
                vector /= np.maximum(np.linalg.norm(vector, axis=2, keepdims=True), 1e-6)
                rgb = vector * 0.5 + 0.5
            height, width = rgb.shape[:2]
            resized = True
        quantized = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
        gray = np.all(quantized[..., 0:1] == quantized[..., 1:3], axis=(0, 1, 2))
        out = quantized[..., :1] if gray else quantized
        temporary = path + '.tmp.png'
        write_png(temporary, out)
        # Read back through Blender's own decoder: every value must survive exactly.
        check = bpy.data.images.load(temporary)
        check.colorspace_settings.name = 'Non-Color'
        decoded = np.empty(width * height * 4, np.float32)
        check.pixels.foreach_get(decoded)
        bpy.data.images.remove(check)
        decoded = np.rint(decoded.reshape(height, width, 4)[::-1, :, :3] * 255.0).astype(np.uint8)
        if not np.array_equal(decoded, np.broadcast_to(out, decoded.shape)):
            fail(f'{name}: the re-encoded PNG doesn\'t decode to the values written')
        after = os.path.getsize(temporary)
        if after < before or resized:
            replace_file(temporary, path)
            print(f'EXPORT {name}: {before / 1e6:.1f} MB to {after / 1e6:.1f} MB ({out.shape[2]} channels, {width} x {height})')
        else:
            os.remove(temporary)
            print(f'EXPORT {name}: {before / 1e6:.1f} MB kept ({after / 1e6:.1f} MB re-encoded)')


main()
