"""Copies every image a .blend reads from outside its own folder into its textures/ folder and points the image there,
relative to the .blend, then saves the .blend.

Run with the .blend closed in Blender, from the repository root:
    blender -b assets/backrooms/BackroomsTestingScene.blend --python tools/blender/localize_textures.py

A file already in textures/ under the same name must be byte-identical, or nothing is saved. Blender keeps the old
file as <name>.blend1 (git-ignored).
"""
import filecmp
import os
import shutil
import sys

import bpy

blend = bpy.data.filepath
home = os.path.dirname(blend)
folder = os.path.join(home, 'textures')
os.makedirs(folder, exist_ok=True)
moved = 0
for image in bpy.data.images:
    if image.source not in {'FILE', 'SEQUENCE', 'TILED'} or image.packed_file is not None or not image.filepath:
        continue
    source = os.path.normpath(bpy.path.abspath(image.filepath))
    if os.path.commonpath([source, home]) == home:
        continue  # already inside the scene's folder
    if not os.path.exists(source):
        print(f'LOCALIZE ERROR: {image.name}: {source} is missing')
        sys.exit(1)
    target = os.path.join(folder, os.path.basename(source))
    if os.path.exists(target):
        if not filecmp.cmp(source, target, shallow=False):
            print(f'LOCALIZE ERROR: {image.name}: {target} exists and differs from {source}')
            sys.exit(1)
    else:
        shutil.copy2(source, target)
    image.filepath = bpy.path.relpath(target, start=home)
    moved += 1
    print(f'LOCALIZE {image.name}: {source} -> {image.filepath}')
for image in bpy.data.images:
    if image.source == 'FILE' and image.packed_file is None and image.filepath:
        path = os.path.normpath(bpy.path.abspath(image.filepath))
        if os.path.commonpath([path, home]) != home or not os.path.exists(path):
            print(f'LOCALIZE ERROR: {image.name} still reads {path}')
            sys.exit(1)
bpy.ops.wm.save_mainfile()
print(f'LOCALIZE saved {blend}: {moved} images now read from textures/')
