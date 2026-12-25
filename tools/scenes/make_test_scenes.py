#!/usr/bin/env python3
"""Writes the generated test scenes (decision 0008) as glTF 2.0 into assets/generated/.

Python standard library only. The output is deterministic: rerun this script after changing it and commit the result.
Buffers and images are embedded as data URIs, so each scene is one self-contained .gltf file.

Scenes:
- cornell_box.gltf: the Cornell box at its measured dimensions, in meters, with the published camera.
- alpha_quad.gltf: a 1 m quad with an alpha-masked 8x8 checker texture (2x2-pixel cells, opaque where the cell's
  x + y is even).
- textured_quad.gltf: every first-version material input and extension, plus extras on the material and the node.
- instancing.gltf: one cube mesh used by two nodes; one is animated with linear, step and cubic-spline channels.
- calabi_yau.gltf: a brushed-metal Calabi-Yau surface turning in four dimensions (passes.CalabiYau).
- skinned_bar.gltf: a 2 m bar skinned to two joints, bending 90 degrees about z over one second.
- white_furnace.gltf: 66 flat-faceted white spheres, a roughness sweep for six material families, for the rendered
  white furnace.
- gray_furnace.gltf: one flat-faceted Lambertian sphere of albedo 0.5, for the rendered gray furnace.
- glass_furnace.gltf: 18 flat-faceted solid glass spheres, a roughness sweep at three IORs, for the rendered glass
  furnace (M10 step 2).
- glass_spheres.gltf: the Cornell box with a smooth and a rough glass sphere in place of its blocks, for the Mitsuba
  cross-validation through glass (M10 step 2).
- glass_spheres_smooth_shaded.gltf: the same spheres with interpolated vertex normals, as modeling tools export smooth
  shading, for the Mitsuba cross-validation of glass's shading normals.
- colored_glass.gltf: glass_spheres' spheres tinted by their base colors and absorbing (KHR_materials_volume's
  attenuation), for the Mitsuba cross-validation of colored glass (M10 step 7).
  pane_before_glass.gltf: the same with a clear thin glass pane between the camera and the spheres, for primary
  surface replacement through a pane into solid glass. pane_pair_before_glass.gltf: two panes, 4 cm apart.
- thin_glass.gltf: the Cornell box with two thin glass panes (M10 step 3): a tinted one level under the light, and a
  clear one standing at a slant before the tall block, for the Mitsuba cross-validation of thin glass.
  thin_glass_invisible.gltf: the same panes index-matched (IOR 1) and untinted, which must render as the Cornell box.
- integrating_sphere.gltf: the camera inside a closed, emissive, gray Lambertian sphere, which renders as 2.
- smooth_sphere.gltf: a coarse white sphere with smooth vertex normals, whose rim must never render black.
- thin_wall.gltf, grazing_emitter.gltf, tiny_emitter.gltf, mirror_corridor.gltf: the validation scenes the reference
  path tracer is compared against Mitsuba 3 on (with cornell_box.gltf).
- mirror_shares.gltf: four quads whose metallic-roughness textures are partly, wholly or not near-mirror metal, and
  one partly with its own cutoff, for the cooker's partly-mirror flag (decision 0235).
- many_lights.gltf: three rooms with 174 small emitter triangles, most behind walls, for the light BVH (M5).
- textured_emitter.gltf: a room lit by a screen whose emission texture is mostly black, for textured emitter
  power (M5).
- light_groups.gltf: two ceiling lamps sharing a mesh and material, and a wall sconce, in two light groups, one of
  them inherited from a parent node (M5).
- streamed_lamp.gltf: a ceiling lamp alone, in light_groups' coordinates: a package of lights only that streams into
  that room, for the radiance cache's package changes (M7).
- spotlight.gltf: a spotlight and a two-sided panel with emission profiles, for the estimator consistency tests (M5).
- moving_lights.gltf: an emissive cube on an animated node, a skinned emissive bar and a static panel, for the light
  BVH's refit (M5).
- terminator_sphere.gltf: a coarse sphere with smooth vertex normals lit from the side by a small panel, whose
  terminator must show no triangle-shaped shadows in the real-time mode (decision 0028).
- grazing_mirror.gltf: the same coarse sphere as a near-mirror in front of a large panel, which it reflects only near
  its rim, at grazing angles, where ReSTIR's BSDF candidates must still find it (decision 0050).
- sponza_lights.gltf: a skylight and lanterns that light the downloaded Sponza as an interior, loaded beside it
  (decisions 0018 and 0019).
- light_through_slot.gltf: a room lit only through a narrow ceiling slot by a large panel in an attic, for
  visibility-aware light candidates (M8).
- thin_pole.gltf: a dark 4 cm pole in front of a lit white backdrop, for the ghosting suite's reveals beside a thin
  occluder: no bleeding of the pole's light into the revealed backdrop (M8 step 6).
- corner_room.gltf: a dim corridor whose right wall ends at a corner into a brightly lit room, for the ghosting suite's
  reveal of a lit room never seen (M8 step 6).
- glossy_floor.gltf: a hall with a dark floor, near-mirror (GGX alpha 0.029) and glossy (0.0625) halves, reflecting colored
  emissive panels and lit boxes,
  for the ghosting suite's walk over a glossy floor: specular reprojection by virtual motion (M8 step 7).
- glass_seams.gltf: glass_room's patterned room with a smooth glass slab sunk 5 mm into the floor and a free-standing
  double-sided mirror, seen by three cameras: the slab's foot (decision 0202's seam), the mirror's back (its
  replacement from behind, 0202) and the slab in the mirror (glass seen in mirrors, 0203).
- mirror_copies.gltf: one flat mirror mesh placed twice in glass_seams' room, for mirror next event estimation's
  copies of a mesh (they share its geometry index).
- mirror_pane.gltf: a flat mirror behind a tinted pane, for mirror next event estimation through thin glass.
- mirrored_glass_fallback.gltf: a glass box seen in a mirror through a clear slab, smooth toward the mirror and rough
  elsewhere, so the chain into it falls back to its face.
- glass_on_emitter.gltf: a clear and an absorbing glass slab sunk into an emissive floor, seen straight down, for
  absorption along a segment inside glass that ends on a surface that isn't glass.
- dispersive_mirror.gltf: a lamp seen through a dispersive slab and then a mirror, for dispersion's bands that leave
  glass for a mirror.
- glass_guide.gltf: glass_room's patterned room with a long thin glass slab (3 x 0.6 x 0.03 m) raised off the floor,
  its end face seen obliquely: a light guide whose chain reflects inside about 48 times (decision 0207).
- mirror_room.gltf: a room with textured walls and floor, a planar mirror on the far wall and a second on a side wall
  that the first shows, for primary surface replacement's motion vectors through one and two mirrors (M8 step 9).
- curved_mirror_room.gltf: mirror_room's room with two smooth mirror spheres, for the replaced pixels' motion through
  curved mirrors (the metal plan's stage 4). curved_mirror_back.gltf: the same with the spheres facing inward and the
  mirror double-sided, seen from behind.
- glass_room.gltf: mirror_room's room with a smooth-shaded glass sphere and a glass cube, for the replaced pixels'
  motion through refracting glass (M10 step 2, stage 3 part 3), and its caustics (decision 0174).
  glass_room_light_only.gltf: the same with a light-only ceiling panel, for light-only emitters' caustics (decision
  0175).
- crossing_object.gltf, door_rooms.gltf, spinning_fan.gltf, swinging_lamp.gltf, waving_figure.gltf: the ghosting
  suite's animated scenes (M8 step 11): an occluder crossing a bright panel, a door opening from a dark room onto a lit
  one, a fan's blades turning in front of a light, a lamp swinging on its cord as a room's only light, and a skinned
  figure waving its arms in front of a bright panel.
- light_only.gltf, light_only_twin.gltf: a floor lit by one quad, light-only in the first and an ordinary emitter in
  the twin, with a display-only panel in the first and a black, non-emissive one in the twin (decision 0100): the
  floors must match, and only the first's quad is invisible.
- light_only_glossy.gltf: light_only's floor and light-only quad with two conductor walls (GGX alpha 0.04 and 0.16)
  standing on the floor, so indirect paths meet glossy vertices under a light-only emitter (decision 0126).
- receive_only.gltf, receive_only_black.gltf, receive_only_dark.gltf, receive_only_dark_twin.gltf: a white panel lit
  point-blank by a light-only quad, beside two mirror strips in the floor (decision 0127). Receive-only against black
  over a gray floor (the floors must match), and receive-only against ordinary over a black floor (the panel, seen
  directly and in the strips, must match).
- cycles_calibration.gltf: tools/blender/calibrate_cycles.py's scene as the Backrooms export converts it: a 0.59 m,
  10 W Cycles area light 2 m above a white floor of albedo 0.8, as a light-only quad of radiance P / (pi A), for the
  Blender units' calibration (the design notes).
"""

import base64
import cmath
import json
import math
import struct
import zlib
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[2] / "assets" / "generated"

FLOAT = 5126
UINT8 = 5121
UINT32 = 5125
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963


def png(width, height, channels, pixel):
    """An 8-bit PNG; pixel(x, y) returns a tuple of `channels` ints."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # no filter
        for x in range(width):
            rows.extend(pixel(x, y))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    color_type = {3: 2, 4: 6}[channels]
    header = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(rows), 9))
            + chunk(b"IEND", b""))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def normalize(v):
    length = math.sqrt(dot(v, v))
    return tuple(x / length for x in v)


def quat_axis_angle(axis, degrees):
    """A unit quaternion as glTF stores it: (x, y, z, w)."""
    half = math.radians(degrees) / 2.0
    s = math.sin(half)
    ax = normalize(axis)
    return (ax[0] * s, ax[1] * s, ax[2] * s, math.cos(half))


class Gltf:
    def __init__(self):
        self.doc = {
            "asset": {"version": "2.0", "generator": "VCPathTracer tools/scenes/make_test_scenes.py"},
            "scene": 0,
            "scenes": [{"nodes": []}],
            "nodes": [],
            "meshes": [],
            "materials": [],
            "accessors": [],
            "bufferViews": [],
            "buffers": [],
            "images": [],
            "samplers": [],
            "textures": [],
            "skins": [],
            "animations": [],
            "cameras": [],
        }
        self.data = bytearray()
        self.extensions = set()

    def _add(self, key, value):
        self.doc[key].append(value)
        return len(self.doc[key]) - 1

    def view(self, payload, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(payload)}
        if target is not None:
            view["target"] = target
        self.data.extend(payload)
        return self._add("bufferViews", view)

    def accessor(self, values, kind, component=FLOAT, target=None, bounds=False):
        """values: a list of tuples (or of numbers for SCALAR)."""
        rows = [v if isinstance(v, tuple) else (v,) for v in values]
        code = {FLOAT: "f", UINT8: "B", UINT32: "I"}[component]
        payload = b"".join(struct.pack("<" + code * len(r), *r) for r in rows)
        accessor = {
            "bufferView": self.view(payload, target),
            "componentType": component,
            "count": len(rows),
            "type": kind,
        }
        if bounds:
            accessor["min"] = [min(r[i] for r in rows) for i in range(len(rows[0]))]
            accessor["max"] = [max(r[i] for r in rows) for i in range(len(rows[0]))]
        return self._add("accessors", accessor)

    def primitive(self, positions, normals, uvs, indices, material, joints=None, weights=None):
        attributes = {
            "POSITION": self.accessor(positions, "VEC3", target=ARRAY_BUFFER, bounds=True),
            "NORMAL": self.accessor(normals, "VEC3", target=ARRAY_BUFFER),
            "TEXCOORD_0": self.accessor(uvs, "VEC2", target=ARRAY_BUFFER),
        }
        if joints is not None:
            attributes["JOINTS_0"] = self.accessor(joints, "VEC4", UINT8, target=ARRAY_BUFFER)
            attributes["WEIGHTS_0"] = self.accessor(weights, "VEC4", target=ARRAY_BUFFER)
        return {
            "attributes": attributes,
            "indices": self.accessor(indices, "SCALAR", UINT32, target=ELEMENT_ARRAY_BUFFER),
            "material": material,
        }

    def mesh(self, name, primitives):
        return self._add("meshes", {"name": name, "primitives": primitives})

    def node(self, name, root=True, **fields):
        index = self._add("nodes", {"name": name, **fields})
        if root:
            self.doc["scenes"][0]["nodes"].append(index)
        return index

    def material(self, name, **fields):
        return self._add("materials", {"name": name, **fields})

    def texture(self, png_bytes):
        if not self.doc["samplers"]:
            # Linear filtering with linear mips, repeat wrapping.
            self._add("samplers", {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
        image = self._add("images", {"uri": "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")})
        return self._add("textures", {"sampler": 0, "source": image})

    def write(self, name):
        if self.data:
            uri = "data:application/octet-stream;base64," + base64.b64encode(bytes(self.data)).decode("ascii")
            self.doc["buffers"].append({"byteLength": len(self.data), "uri": uri})
        # glTF forbids empty top-level arrays.
        doc = {key: value for key, value in self.doc.items() if value != []}
        if self.extensions:
            doc["extensionsUsed"] = sorted(self.extensions)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        path = OUTPUT / name
        path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(OUTPUT.parents[1])} ({path.stat().st_size} bytes)")


def quad_primitive(gltf, corners, facing, material):
    """A planar quad, wound so its geometric normal points along `facing` (counterclockwise front faces). The corners
    get UVs (0, 0), (1, 0), (1, 1), (0, 1) in the order given, and keep them when the winding is reversed."""
    normal = normalize(cross(sub(corners[1], corners[0]), sub(corners[2], corners[0])))
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    if dot(normal, facing) < 0:
        corners = [corners[0], corners[3], corners[2], corners[1]]
        uvs = [uvs[0], uvs[3], uvs[2], uvs[1]]
        normal = tuple(-x for x in normal)
    return gltf.primitive(corners, [normal] * 4, uvs, [0, 1, 2, 0, 2, 3], material)


# --- Cornell box ------------------------------------------------------------------------------------------------------
# Measured geometry from the Cornell Program of Computer Graphics, "Cornell Box Data", in millimeters. Right-handed,
# y up, the camera looking along +z: the red wall (x = 556) is on the camera's left and the green one (x = 0) on its
# right.

CORNELL_ROOM = {
    "floor": [(552.8, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 559.2), (549.6, 0.0, 559.2)],
    "ceiling": [(556.0, 548.8, 0.0), (556.0, 548.8, 559.2), (0.0, 548.8, 559.2), (0.0, 548.8, 0.0)],
    "back wall": [(549.6, 0.0, 559.2), (0.0, 0.0, 559.2), (0.0, 548.8, 559.2), (556.0, 548.8, 559.2)],
    "right wall": [(0.0, 0.0, 559.2), (0.0, 0.0, 0.0), (0.0, 548.8, 0.0), (0.0, 548.8, 559.2)],
    "left wall": [(552.8, 0.0, 0.0), (549.6, 0.0, 559.2), (556.0, 548.8, 559.2), (556.0, 548.8, 0.0)],
}
CORNELL_SHORT_BLOCK = [
    [(130.0, 165.0, 65.0), (82.0, 165.0, 225.0), (240.0, 165.0, 272.0), (290.0, 165.0, 114.0)],
    [(290.0, 0.0, 114.0), (290.0, 165.0, 114.0), (240.0, 165.0, 272.0), (240.0, 0.0, 272.0)],
    [(130.0, 0.0, 65.0), (130.0, 165.0, 65.0), (290.0, 165.0, 114.0), (290.0, 0.0, 114.0)],
    [(82.0, 0.0, 225.0), (82.0, 165.0, 225.0), (130.0, 165.0, 65.0), (130.0, 0.0, 65.0)],
    [(240.0, 0.0, 272.0), (240.0, 165.0, 272.0), (82.0, 165.0, 225.0), (82.0, 0.0, 225.0)],
]
CORNELL_TALL_BLOCK = [
    [(423.0, 330.0, 247.0), (265.0, 330.0, 296.0), (314.0, 330.0, 456.0), (472.0, 330.0, 406.0)],
    [(423.0, 0.0, 247.0), (423.0, 330.0, 247.0), (472.0, 330.0, 406.0), (472.0, 0.0, 406.0)],
    [(472.0, 0.0, 406.0), (472.0, 330.0, 406.0), (314.0, 330.0, 456.0), (314.0, 0.0, 456.0)],
    [(314.0, 0.0, 456.0), (314.0, 330.0, 456.0), (265.0, 330.0, 296.0), (265.0, 0.0, 296.0)],
    [(265.0, 0.0, 296.0), (265.0, 330.0, 296.0), (423.0, 330.0, 247.0), (423.0, 0.0, 247.0)],
]
# The published light sits in the ceiling plane (y = 548.8). It's moved 0.1 mm down so a ray can't hit the light and
# the ceiling at the same distance.
CORNELL_LIGHT = [(343.0, 548.7, 227.0), (343.0, 548.7, 332.0), (213.0, 548.7, 332.0), (213.0, 548.7, 227.0)]


def millimeters(points):
    return [tuple(c * 0.001 for c in p) for p in points]


def centroid(faces):
    points = [p for face in faces for p in face]
    return tuple(sum(c) / len(points) for c in zip(*points))


def cornell_box(blocks=True, write=True, gray=False):
    """The Cornell box: its room, light, camera and, with `blocks`, its two blocks. Returns the glTF, written as
    cornell_box.gltf when it has its blocks. With `gray`, every wall is a neutral 0.75 and there is no ceiling light:
    a room for spectral comparisons, which hold only colorless materials and white emitters."""
    gltf = Gltf()
    gltf.extensions.update({"KHR_materials_emissive_strength", "KHR_materials_specular"})
    # RGB approximations of the measured reflectances, as in Mitsuba's cbox scene. Lambertian, without the default
    # specular layer, so Mitsuba's `diffuse` renders them identically (M4 cross-validation).
    diffuse = {"metallicFactor": 0.0, "roughnessFactor": 1.0}
    no_specular = {"extensions": {"KHR_materials_specular": {"specularFactor": 0.0}}}
    white = gltf.material("white", pbrMetallicRoughness={"baseColorFactor": [0.725, 0.71, 0.68, 1.0], **diffuse},
                          **no_specular)
    red = gltf.material("red", pbrMetallicRoughness={"baseColorFactor": [0.63, 0.065, 0.05, 1.0], **diffuse},
                        **no_specular)
    green = gltf.material("green", pbrMetallicRoughness={"baseColorFactor": [0.14, 0.45, 0.091, 1.0], **diffuse},
                          **no_specular)
    # (17, 12, 4) cd/m², as color times strength: Mitsuba's cbox radiance in its units, here a dim (0.17, 0.12, 0.04)
    # in stored units. The exporter writes stored units to Mitsuba, so the two match at any scale.
    light = gltf.material(
        "light",
        pbrMetallicRoughness={"baseColorFactor": [0.78, 0.78, 0.78, 1.0], **diffuse},
        emissiveFactor=[1.0, 12.0 / 17.0, 4.0 / 17.0],
        extensions={"KHR_materials_emissive_strength": {"emissiveStrength": 17.0},
                    "KHR_materials_specular": {"specularFactor": 0.0}},
    )

    inside = (278.0, 274.4, 279.6)
    room_materials = {"left wall": red, "right wall": green}
    if gray:
        gray_material = gltf.material("gray", pbrMetallicRoughness={"baseColorFactor": [0.75, 0.75, 0.75, 1.0],
                                                                    **diffuse}, **no_specular)
        white = gray_material
        room_materials = {}
    room = []
    for name, corners in CORNELL_ROOM.items():
        center = centroid([corners])
        room.append(quad_primitive(gltf, millimeters(corners), sub(inside, center), room_materials.get(name, white)))
    gltf.node("room", mesh=gltf.mesh("room", room))

    for name, faces in (("short block", CORNELL_SHORT_BLOCK), ("tall block", CORNELL_TALL_BLOCK)) if blocks else ():
        center = centroid(faces)
        primitives = [quad_primitive(gltf, millimeters(face), sub(centroid([face]), center), white) for face in faces]
        gltf.node(name, mesh=gltf.mesh(name, primitives))

    if not gray:
        gltf.node("light",
                  mesh=gltf.mesh("light", [quad_primitive(gltf, millimeters(CORNELL_LIGHT), (0, -1, 0), light)]))

    # A 35 mm lens on 25 mm film: a vertical field of view of 2 atan(12.5 / 35). glTF cameras look down their local
    # -z, so a half turn about y points this one along +z.
    camera = gltf._add("cameras", {
        "name": "cornell camera",
        "type": "perspective",
        "perspective": {"yfov": 2.0 * math.atan(12.5 / 35.0), "znear": 0.01},
    })
    gltf.node("camera", camera=camera, translation=[0.278, 0.273, -0.8], rotation=[0.0, 1.0, 0.0, 0.0])
    if blocks and write:
        gltf.write("cornell_box.gltf")
    return gltf


def glass_spheres(smooth_shaded=False):
    """The Cornell box with two solid glass spheres (IOR 1.5) in place of its blocks: smooth on the left (two deltas),
    rough on the right (roughness 0.5), flat-faceted so both renderers shade the same facets. For the Mitsuba
    cross-validation of the reference through glass (M10 step 2, stage 2), with Mitsuba's `dielectric` and
    `roughdielectric`. With `smooth_shaded`, the facets carry the true sphere's normals at their vertices
    (glass_spheres_smooth_shaded.gltf): every refraction then bends about an interpolated shading normal, as on a
    smooth-shaded model."""
    gltf = cornell_box(blocks=False)
    gltf.extensions.update({"KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_ior"})
    radius = 0.1
    sphere = faceted_sphere(gltf, radius, 3, smooth=smooth_shaded)
    for name, roughness, x in (("smooth glass", 0.0, 0.17), ("rough glass", 0.5, 0.39)):
        material = gltf.material(name, pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                             "metallicFactor": 0.0, "roughnessFactor": roughness},
                                 extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                             "KHR_materials_volume": {"thicknessFactor": 2.0 * radius},
                                             "KHR_materials_ior": {"ior": 1.5}})
        mesh = gltf.mesh(name, [{**sphere, "material": material}])
        # Resting on the floor (y = 0), 1 mm above it so no facet touches it.
        gltf.node(name, mesh=mesh, translation=[x, radius + 0.001, 0.25])
    gltf.write("glass_spheres_smooth_shaded.gltf" if smooth_shaded else "glass_spheres.gltf")


def glass_slab_floor(colored=False):
    """The Cornell box with a slab of smooth solid glass standing on its floor, as the Backrooms' diamond pane stands:
    0.4 m wide, 0.12 m tall and 3 cm thick, IOR 2.42, its foot on the floor
    (y = 0), across the room 0.35 m in. The camera looks down through the slab's lower part at the floor behind it,
    whose light comes back through the slab from the lit room in front: primary surface replacement through solid glass
    onto a surface outside it, against the reference. It converges, with this light or a light-only one, where the
    Backrooms' diamond pane reads its floor about a third dark: that bias needs more of the bay than this.
    With `colored` (colored_slab_floor.gltf), the glass absorbs toward orange within a centimeter and its foot is sunk
    1 cm under the floor, so the floor runs through the body, with a glowing strip lying on it inside: reflections inside
    the slab end on the strip, and their last segment must be absorbed though it meets no glass face."""
    gltf = cornell_box(blocks=False, write=False)
    gltf.extensions.update({"KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_ior"})
    thickness = 0.03
    material = gltf.material("slab glass", pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                                "metallicFactor": 0.0, "roughnessFactor": 0.0},
                             extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                         "KHR_materials_volume": {"thicknessFactor": thickness,
                                                                  **({"attenuationColor": [0.9, 0.6, 0.3],
                                                                      "attenuationDistance": 0.02} if colored else {})},
                                         "KHR_materials_ior": {"ior": 2.42}})
    lo, hi = (0.078, -0.01 if colored else 0.0, 0.35), (0.478, 0.12, 0.35 + thickness)
    gltf.node("slab", mesh=gltf.mesh("slab", [quad_primitive(gltf, corners, normal, material)
                                              for _, corners, normal in box_faces(lo, hi)]))
    if colored:
        glow = emitter(gltf, "strip inside", (1.0, 1.0, 1.0))
        strip = [(0.1, 0.0005, 0.351), (0.456, 0.0005, 0.351), (0.456, 0.0005, 0.379), (0.1, 0.0005, 0.379)]
        gltf.node("strip inside", mesh=gltf.mesh("strip inside", [quad_primitive(gltf, strip, (0, 1, 0), glow)]))
    gltf.write("colored_slab_floor.gltf" if colored else "glass_slab_floor.gltf")


def colored_glass(pane=False, panes=1):
    """glass_spheres' box and spheres in color (M10 step 7): the smooth sphere tinted pale orange by its base color and
    absorbing toward blue (KHR_materials_volume's attenuation: (0.35, 0.65, 0.9) kept over 0.2 m, its diameter), the
    rough one tinted green by its base color and absorbing toward orange. Each crossing of the surface takes the square
    root of the base color, as Cycles' Principled BSDF; the absorption follows Beer-Lambert's law along each path's
    length inside. For the Mitsuba cross-validation, with specular_transmittance and an absorbing interior medium.
    With `pane` (pane_before_glass.gltf), a clear thin glass pane stands at a 20 degree slant between the camera and
    both spheres, so the camera sees solid glass through a pane first (primary surface replacement through both).
    With `panes` 2 (pane_pair_before_glass.gltf), a second pane stands 4 cm behind the first, as double glazing: the
    chain crosses two panes and no mirror before the glass, and the front pane's reflection stays its leftover light."""
    gltf = cornell_box(blocks=False, write=False)
    gltf.extensions.update({"KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_ior"})
    radius = 0.1
    sphere = faceted_sphere(gltf, radius, 3)
    for name, roughness, x, base, attenuation in (
            ("smooth colored glass", 0.0, 0.17, (0.95, 0.8, 0.6), (0.35, 0.65, 0.9)),
            ("rough colored glass", 0.5, 0.39, (0.6, 0.9, 0.7), (0.9, 0.6, 0.35))):
        material = gltf.material(name, pbrMetallicRoughness={"baseColorFactor": [*base, 1.0], "metallicFactor": 0.0,
                                                             "roughnessFactor": roughness},
                                 extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                             "KHR_materials_volume": {"thicknessFactor": 2.0 * radius,
                                                                      "attenuationColor": list(attenuation),
                                                                      "attenuationDistance": 2.0 * radius},
                                             "KHR_materials_ior": {"ior": 1.5}})
        mesh = gltf.mesh(name, [{**sphere, "material": material}])
        gltf.node(name, mesh=mesh, translation=[x, radius + 0.001, 0.25])
    if pane:
        clear = gltf.material("clear pane", pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                                 "metallicFactor": 0.0, "roughnessFactor": 0.0},
                              extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                          "KHR_materials_ior": {"ior": 1.5}},
                              doubleSided=True)
        # 0.5 m wide and 0.32 m tall, its center at (0.28, 0.16, 0.08), turned 20 degrees about y from facing the
        # camera.
        angle = math.radians(20.0)
        half = (0.25 * math.cos(angle), 0.0, 0.25 * math.sin(angle))
        center = (0.28, 0.16, 0.08)
        slant = [(center[0] - half[0], 0.32, center[2] - half[2]), (center[0] + half[0], 0.32, center[2] + half[2]),
                 (center[0] + half[0], 0.0, center[2] + half[2]), (center[0] - half[0], 0.0, center[2] - half[2])]
        facing = (math.sin(angle), 0.0, -math.cos(angle))
        gltf.node("clear pane", mesh=gltf.mesh("clear pane", [quad_primitive(gltf, slant, facing, clear)]))
        if panes == 2:
            behind = [(x - 0.04 * facing[0], y, z - 0.04 * facing[2]) for x, y, z in slant]
            gltf.node("second pane", mesh=gltf.mesh("second pane", [quad_primitive(gltf, behind, facing, clear)]))
    gltf.write("pane_pair_before_glass.gltf" if panes == 2 else "pane_before_glass.gltf" if pane else
               "colored_glass.gltf")


def dispersive_glass(metal_plate=False, mirrored=False, brilliant=False):
    """Dispersion (M10 step 7): the gray Cornell room lit by a white strip light low on its back wall, which shines
    through two dispersive smooth glass objects onto the floor before them, toward the camera. On the camera's right a
    smooth-shaded ball lens (IOR 1.5, Abbe number 10, an exaggerated flint) focuses the strip into a caustic with
    colored fringes; on its left a flat-faceted gem (80 facets, IOR 2.42 as diamond, Abbe number 20) splits it into colored
    spots, and the camera sees the light through both. Colorless and lit white, for the spectral Mitsuba cross-
    validation (export_mitsuba.py's dispersive dielectric and sensor of the reference's RGB response). With
    `metal_plate` (dispersive_glass_metal.gltf), a rough metal plate (roughness 0.35) lies on the floor before the glass,
    where the caustics land: a glossy surface the dispersed light reaches (decision 0212). With `mirrored`
    (dispersive_glass_mirror.gltf), the strip hangs 0.11 m before the back wall and faces it, where a smooth mirror sends
    its light to the glass: a path from the floor finds it through the glass, then off the mirror. With `brilliant`
    (brilliant_diamond.gltf), one round brilliant of diamond (IOR 2.417, Abbe number 55.3) takes the two objects' place,
    its table tilted toward the camera: long chains of total reflection inside, which the gem's round shape lacks."""""
    gltf = cornell_box(blocks=False, write=False, gray=True)
    gltf.extensions.update({"KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_ior",
                            "KHR_materials_dispersion"})
    radius = 0.1
    for name, ior, abbe, x, subdivisions, smooth in () if brilliant else (("dispersive ball", 1.5, 10.0, 0.17, 3, True),
                                                                          ("dispersive gem", 2.42, 20.0, 0.39, 1, False)):
        material = gltf.material(name, pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                             "metallicFactor": 0.0, "roughnessFactor": 0.0},
                                 extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                             "KHR_materials_volume": {"thicknessFactor": 2.0 * radius},
                                             "KHR_materials_ior": {"ior": ior},
                                             "KHR_materials_dispersion": {"dispersion": 20.0 / abbe}})
        shape = faceted_sphere(gltf, radius, subdivisions, smooth=smooth)
        gltf.node(name, mesh=gltf.mesh(name, [{**shape, "material": material}]), translation=[x, radius + 0.001, 0.25])
    if brilliant:
        diamond = gltf.material("diamond", pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                                 "metallicFactor": 0.0, "roughnessFactor": 0.0},
                                extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                            "KHR_materials_volume": {"thicknessFactor": radius},
                                            "KHR_materials_ior": {"ior": 2.417},
                                            "KHR_materials_dispersion": {"dispersion": 20.0 / 55.3}})
        # Turned 55 degrees about x, the table toward the camera (-z), and 7 about its own axis, off the room's symmetry.
        tilt, spin = math.radians(-55.0) / 2.0, math.radians(7.0) / 2.0
        rotation = [math.sin(tilt) * math.cos(spin), math.cos(tilt) * math.sin(spin),
                    math.sin(tilt) * math.sin(spin), math.cos(tilt) * math.cos(spin)]
        gltf.node("diamond", mesh=gltf.mesh("diamond", [{**brilliant_cut(gltf, 0.13), "material": diamond}]),
                  translation=[0.28, 0.16, 0.22], rotation=rotation)
    strip = gltf.material("strip light", pbrMetallicRoughness={"baseColorFactor": [0.0, 0.0, 0.0, 1.0],
                                                                "metallicFactor": 0.0, "roughnessFactor": 1.0},
                          emissiveFactor=[1.0, 1.0, 1.0],
                          extensions={"KHR_materials_emissive_strength": {"emissiveStrength": 400.0},
                                      "KHR_materials_specular": {"specularFactor": 0.0}})
    # 0.3 m wide and 0.06 m tall, 0.1 mm before the back wall (z = 0.5592), its center 0.35 m up.
    depth, facing = (0.45, (0, 0, 1)) if mirrored else (0.5591, (0, 0, -1))
    corners = [(0.13, 0.38, depth), (0.43, 0.38, depth), (0.43, 0.32, depth), (0.13, 0.32, depth)]
    gltf.node("strip light", mesh=gltf.mesh("strip light", [quad_primitive(gltf, corners, facing, strip)]))
    if mirrored:
        mirror = gltf.material("back mirror", pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                                     "metallicFactor": 1.0, "roughnessFactor": 0.0})
        plane = [(0.03, 0.5, 0.559), (0.53, 0.5, 0.559), (0.53, 0.02, 0.559), (0.03, 0.02, 0.559)]
        gltf.node("back mirror", mesh=gltf.mesh("back mirror", [quad_primitive(gltf, plane, (0, 0, -1), mirror)]))
    if metal_plate:
        metal = gltf.material("metal plate", pbrMetallicRoughness={"baseColorFactor": [0.9, 0.9, 0.9, 1.0],
                                                                    "metallicFactor": 1.0, "roughnessFactor": 0.35})
        plate = [(0.0, 0.0005, -0.1), (0.4, 0.0005, -0.1), (0.4, 0.0005, 0.2), (0.0, 0.0005, 0.2)]
        gltf.node("metal plate", mesh=gltf.mesh("metal plate", [quad_primitive(gltf, plate, (0, 1, 0), metal)]))
    gltf.write("brilliant_diamond.gltf" if brilliant else
               "dispersive_glass_metal.gltf" if metal_plate else "dispersive_glass_mirror.gltf" if mirrored else
               "dispersive_glass.gltf")


def thin_glass(invisible=False):
    """The Cornell box with two thin glass panes (M10 step 3): KHR_materials_transmission at 1 without a volume, the
    glTF rule for thin-walled. One hangs level 0.15 m under the light, tinted, so the light reaches the room through it
    (shadow rays' transmittance and the BSDF rays' pass-through, by MIS); one stands at a 35 degree slant before the
    tall block, clear, so the camera sees through and in it. With `invisible`, both are index-matched and untinted
    (thin_glass_invisible.gltf), and the image must be the Cornell box's."""
    gltf = cornell_box(blocks=True, write=False)
    gltf.extensions.update({"KHR_materials_transmission", "KHR_materials_ior"})

    def pane_material(name, tint):
        return gltf.material(name, pbrMetallicRoughness={"baseColorFactor": [*tint, 1.0], "metallicFactor": 0.0,
                                                         "roughnessFactor": 0.0},
                             extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                         "KHR_materials_ior": {"ior": 1.0 if invisible else 1.5}},
                             doubleSided=True)

    tinted = pane_material("tinted pane", (1.0, 1.0, 1.0) if invisible else (0.95, 0.8, 0.6))
    clear = pane_material("clear pane", (1.0, 1.0, 1.0))
    level = [(0.38, 0.4, 0.2), (0.38, 0.4, 0.36), (0.18, 0.4, 0.36), (0.18, 0.4, 0.2)]
    gltf.node("tinted pane", mesh=gltf.mesh("tinted pane", [quad_primitive(gltf, level, (0, -1, 0), tinted)]))
    # 0.24 m wide and 0.3 m tall, its center at (0.31, 0.17, 0.2), turned 35 degrees about y from facing the camera.
    angle = math.radians(35.0)
    half = (0.12 * math.cos(angle), 0.0, 0.12 * math.sin(angle))
    center = (0.31, 0.17, 0.2)
    slant = [(center[0] - half[0], 0.32, center[2] - half[2]), (center[0] + half[0], 0.32, center[2] + half[2]),
             (center[0] + half[0], 0.02, center[2] + half[2]), (center[0] - half[0], 0.02, center[2] - half[2])]
    facing = (math.sin(angle), 0.0, -math.cos(angle))
    gltf.node("clear pane", mesh=gltf.mesh("clear pane", [quad_primitive(gltf, slant, facing, clear)]))
    gltf.write("thin_glass_invisible.gltf" if invisible else "thin_glass.gltf")


# --- Fixtures ---------------------------------------------------------------------------------------------------------

UNIT_QUAD = [(-0.5, 0.5, 0.0), (0.5, 0.5, 0.0), (0.5, -0.5, 0.0), (-0.5, -0.5, 0.0)]  # facing +z, uv (0,0) top-left


def mirror_shares():
    # Four materials whose metallic-roughness textures hold different shares of near-mirror metal (decision 0235). A
    # fully metallic texel is stored as 254, as JPEG leaves it; smooth is roughness 40 / 255 (GGX alpha 0.025), rough
    # 200 / 255.
    gltf = Gltf()
    thread = png(16, 16, 3, lambda x, y: (0, 40, 254) if x % 4 == 0 else (0, 200, 0))  # a quarter: partly a mirror
    whole = png(16, 16, 3, lambda x, y: (0, 40, 254))  # every texel: wholly a mirror
    rough = png(16, 16, 3, lambda x, y: (0, 200, 255))  # metal, none smooth: not a mirror
    materials = [
        ("thread", thread, {}),
        ("whole", whole, {}),
        ("rough", rough, {}),
        ("own cutoff", thread, {"extras": {"mirrorMaxRoughness": 0.3}}),
    ]
    quads = []
    for i, (name, image, fields) in enumerate(materials):
        material = gltf.material(
            name,
            pbrMetallicRoughness={"metallicRoughnessTexture": {"index": gltf.texture(image)}},
            **fields,
        )
        corners = [(x + 1.5 * i, y, z) for (x, y, z) in UNIT_QUAD]
        quads.append(quad_primitive(gltf, corners, (0, 0, 1), material))
    gltf.node("quads", mesh=gltf.mesh("quads", quads))
    gltf.write("mirror_shares.gltf")


def alpha_quad():
    gltf = Gltf()
    checker = png(8, 8, 4, lambda x, y: (255, 255, 255, 255 if (x // 2 + y // 2) % 2 == 0 else 0))
    material = gltf.material(
        "alpha checker",
        pbrMetallicRoughness={"baseColorTexture": {"index": gltf.texture(checker)}, "metallicFactor": 0.0},
        alphaMode="MASK",
        alphaCutoff=0.5,
        doubleSided=True,
    )
    gltf.node("quad", mesh=gltf.mesh("quad", [quad_primitive(gltf, UNIT_QUAD, (0, 0, 1), material)]))
    gltf.write("alpha_quad.gltf")


def textured_quad():
    gltf = Gltf()
    gltf.extensions.update({"KHR_materials_emissive_strength", "KHR_materials_specular", "KHR_materials_ior"})
    base = png(16, 16, 3, lambda x, y: (x * 17, y * 17, 128))
    # glTF packs roughness in G and metallic in B.
    metallic_roughness = png(16, 16, 3, lambda x, y: (0, x * 17, y * 17))
    normal = png(16, 16, 3, lambda x, y: (128, 128, 255))
    emission = png(16, 16, 3, lambda x, y: (255, 128, 0))
    material = gltf.material(
        "every input",
        pbrMetallicRoughness={
            "baseColorFactor": [1.0, 0.5, 0.25, 1.0],
            "baseColorTexture": {"index": gltf.texture(base)},
            "metallicFactor": 0.25,
            "roughnessFactor": 0.75,
            "metallicRoughnessTexture": {"index": gltf.texture(metallic_roughness)},
        },
        normalTexture={"index": gltf.texture(normal), "scale": 1.0},
        emissiveTexture={"index": gltf.texture(emission)},
        emissiveFactor=[1.0, 1.0, 1.0],
        extensions={
            "KHR_materials_emissive_strength": {"emissiveStrength": 5000.0},
            "KHR_materials_specular": {"specularFactor": 0.5},
            "KHR_materials_ior": {"ior": 1.45},
        },
        # What the Blender export add-on writes (plan: Scene, assets, and acceleration structures > Asset pipeline).
        extras={"f82Tint": [0.9, 0.8, 0.7], "emissionHdr": False, "mirrorMaxRoughness": 0.3},
    )
    mesh = gltf.mesh("quad", [quad_primitive(gltf, UNIT_QUAD, (0, 0, 1), material)])
    gltf.node("quad", mesh=mesh, extras={"lightGroup": "lamp"})
    gltf.write("textured_quad.gltf")


def cube_primitive(gltf, material):
    """A unit cube centered at the origin, flat-shaded: 24 vertices, 12 triangles."""
    positions, normals, uvs, indices = [], [], [], []
    for axis in range(3):
        for sign in (1.0, -1.0):
            n = [0.0, 0.0, 0.0]
            n[axis] = sign
            u = [0.0, 0.0, 0.0]
            u[(axis + 1) % 3] = 1.0
            v = cross(tuple(n), tuple(u))
            base = len(positions)
            for du, dv in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                positions.append(tuple(0.5 * n[i] + du * u[i] + dv * v[i] for i in range(3)))
                normals.append(tuple(n))
                uvs.append((du + 0.5, 0.5 - dv))
            indices += [base, base + 1, base + 2, base, base + 2, base + 3]
    return gltf.primitive(positions, normals, uvs, indices, material)


def instancing():
    gltf = Gltf()
    material = gltf.material("gray", pbrMetallicRoughness={"baseColorFactor": [0.5, 0.5, 0.5, 1.0]})
    cube = gltf.mesh("cube", [cube_primitive(gltf, material)])
    still = gltf.node("still cube", root=False, mesh=cube, translation=[-1.0, 0.0, 0.0])
    moving = gltf.node("moving cube", root=False, mesh=cube, translation=[1.0, 0.0, 0.0])
    gltf.node("root", children=[still, moving])

    # One channel per interpolation mode, with values easy to check by hand:
    # - translation, linear: (1, 0, 0) at t = 0 to (1, 2, 0) at t = 1
    # - rotation, step: identity until t = 0.5, then a quarter turn about y
    # - scale, cubic spline with zero tangents: 1 + 3t^2 - 2t^3 per axis, so 1.5 at t = 0.5
    times = gltf.accessor([0.0, 1.0], "SCALAR", bounds=True)
    step_times = gltf.accessor([0.0, 0.5], "SCALAR", bounds=True)
    translations = gltf.accessor([(1.0, 0.0, 0.0), (1.0, 2.0, 0.0)], "VEC3")
    rotations = gltf.accessor([(0.0, 0.0, 0.0, 1.0), quat_axis_angle((0, 1, 0), 90.0)], "VEC4")
    zero = (0.0, 0.0, 0.0)
    scales = gltf.accessor([zero, (1.0, 1.0, 1.0), zero, zero, (2.0, 2.0, 2.0), zero], "VEC3")
    gltf._add("animations", {
        "name": "move",
        "samplers": [
            {"input": times, "output": translations, "interpolation": "LINEAR"},
            {"input": step_times, "output": rotations, "interpolation": "STEP"},
            {"input": times, "output": scales, "interpolation": "CUBICSPLINE"},
        ],
        "channels": [
            {"sampler": 0, "target": {"node": moving, "path": "translation"}},
            {"sampler": 1, "target": {"node": moving, "path": "rotation"}},
            {"sampler": 2, "target": {"node": moving, "path": "scale"}},
        ],
    })
    gltf.write("instancing.gltf")


def skinned_bar():
    gltf = Gltf()
    material = gltf.material("bar", pbrMetallicRoughness={"baseColorFactor": [0.8, 0.3, 0.2, 1.0]})

    # A 0.2 x 2 x 0.2 m bar along +y, 8 segments, 4 flat sides. The tip joint (at y = 1) takes over between
    # y = 0.75 and y = 1.25.
    segments, half = 8, 0.1
    positions, normals, uvs, indices, joints, weights = [], [], [], [], [], []
    sides = [((1, 0, 0), (0, 0, -1)), ((0, 0, 1), (1, 0, 0)), ((-1, 0, 0), (0, 0, 1)), ((0, 0, -1), (-1, 0, 0))]
    for normal, tangent in sides:
        base = len(positions)
        for ring in range(segments + 1):
            y = 2.0 * ring / segments
            tip = min(max((y - 0.75) / 0.5, 0.0), 1.0)
            for edge in (-1.0, 1.0):
                positions.append(tuple(half * normal[i] + edge * half * tangent[i] + (y if i == 1 else 0.0)
                                       for i in range(3)))
                normals.append(tuple(float(c) for c in normal))
                uvs.append(((edge + 1.0) / 2.0, ring / segments))
                joints.append((0, 1, 0, 0))
                weights.append((1.0 - tip, tip, 0.0, 0.0))
        for ring in range(segments):
            a, b = base + 2 * ring, base + 2 * ring + 1
            c, d = a + 2, b + 2
            indices += [a, b, d, a, d, c]
    mesh = gltf.mesh("bar", [gltf.primitive(positions, normals, uvs, indices, material, joints, weights)])

    root_joint = gltf.node("bone root", children=[1])
    tip_joint = gltf.node("bone tip", root=False, translation=[0.0, 1.0, 0.0])
    # Inverse bind matrices, column-major as glTF stores them: identity for the root, a -1 y translation for the tip.
    identity = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    tip_inverse = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0)
    skin = gltf._add("skins", {
        "name": "bar skin",
        "joints": [root_joint, tip_joint],
        "skeleton": root_joint,
        "inverseBindMatrices": gltf.accessor([identity, tip_inverse], "MAT4"),
    })
    gltf.node("bar", mesh=mesh, skin=skin)

    # The tip turns a quarter turn about z over one second: at t = 1, a vertex at (x, 2, z) lands at (-1, 1 + x, z).
    times = gltf.accessor([0.0, 1.0], "SCALAR", bounds=True)
    rotations = gltf.accessor([(0.0, 0.0, 0.0, 1.0), quat_axis_angle((0, 0, 1), 90.0)], "VEC4")
    gltf._add("animations", {
        "name": "bend",
        "samplers": [{"input": times, "output": rotations, "interpolation": "LINEAR"}],
        "channels": [{"sampler": 0, "target": {"node": tip_joint, "path": "rotation"}}],
    })
    gltf.write("skinned_bar.gltf")


# --- Furnace scenes ---------------------------------------------------------------------------------------------------
# The rendered furnace (plan: Testing > Furnace tests; the design notes, "Furnace spheres are
# flat-faceted"): spheres lit only by the reference's debug environment, nothing else in the scene. Each sphere is a
# subdivided icosahedron with flat facets: every vertex normal is its facet's geometric normal, so a correct renderer
# sees no shading normal below the surface and a facet renders exactly its directional albedo.

FURNACE_RADIUS = 0.4
FURNACE_SUBDIVISIONS = 2  # 320 facets


def icosphere(subdivisions):
    """The facets of a subdivided icosahedron on the unit sphere, wound counterclockwise seen from outside."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    corners = [normalize(p) for p in [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
                                      (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
             (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    triangles = [tuple(corners[i] for i in face) for face in faces]
    for _ in range(subdivisions):
        finer = []
        for a, b, c in triangles:
            ab, bc, ca = (normalize(tuple((x + y) / 2.0 for x, y in zip(p, q))) for p, q in ((a, b), (b, c), (c, a)))
            finer += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        triangles = finer
    for a, b, c in triangles:
        assert dot(cross(sub(b, a), sub(c, a)), a) > 0.0, "a facet faces inward"
    return triangles


def faceted_sphere(gltf, radius, subdivisions, inward=False, smooth=False):
    """A flat-faceted sphere's primitive without a material: three vertices per facet, each with the facet's normal,
    facing out (or in), or with the true sphere's normal when `smooth` (interpolated shading normals that lean away
    from the facets). Meshes share its accessors and set their own material."""
    positions, normals, uvs, indices = [], [], [], []
    for triangle in icosphere(subdivisions):
        points = [tuple(radius * c for c in p) for p in (reversed(triangle) if inward else triangle)]
        normal = normalize(cross(sub(points[1], points[0]), sub(points[2], points[0])))
        indices += [len(positions), len(positions) + 1, len(positions) + 2]
        positions += points
        normals += [normalize(tuple(-c if inward else c for c in q)) for q in points] if smooth else [normal] * 3
        # Each facet gets its own UV triangle, so every facet has a well-defined tangent.
        uvs += [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    return gltf.primitive(positions, normals, uvs, indices, None)


def brilliant_cut(gltf, radius):
    """A round brilliant's primitive without a material, its table up and its girdle at y = 0: the convex solid inside 73
    planes, flat-faceted. Tolkowsky's proportions (the table 53% of the girdle's width, the crown at 34.5 degrees, the
    pavilion at 40.75) with a girdle 2.5% thick, so light entering the crown reflects totally off two pavilion facets.
    Source: Tolkowsky, "Diamond Design", 1919."""
    def plane(azimuth, elevation, through_radius, through_height):
        """The half-space under the plane of a facet facing `azimuth`, `elevation` from the horizon (negative: the
        pavilion's), through the point at that azimuth, radius and height."""
        n = (math.cos(elevation) * math.cos(azimuth), math.sin(elevation), math.cos(elevation) * math.sin(azimuth))
        return n, n[1] * through_height + math.cos(elevation) * through_radius

    eighth, half_step = math.pi / 4.0, math.pi / 8.0
    table, girdle, flat = 0.53, 0.0125, math.cos(math.pi / 16.0)
    crown, star, upper = (math.radians(90.0 - a) for a in (34.5, 21.7, 40.2))
    pavilion, lower = (math.radians(a - 90.0) for a in (40.75, 41.8))
    table_height = girdle + (1.0 - table) * math.tan(math.radians(34.5))
    planes = [((0.0, 1.0, 0.0), table_height)]
    for k in range(8):
        planes.append(plane(k * eighth, crown, 1.0, girdle))
        planes.append(plane(k * eighth + half_step, star, table * math.cos(half_step), table_height))
        planes.append(plane(k * eighth, pavilion, 1.0, -girdle))
    for k in range(16):
        azimuth = (k + 0.5) * half_step
        planes.append(plane(azimuth, upper, flat, girdle))
        planes.append(plane(azimuth, lower, flat, -girdle))
        planes.append(plane(azimuth, 0.0, flat, 0.0))
    corners = []
    for a in range(len(planes)):
        for b in range(a + 1, len(planes)):
            for c in range(b + 1, len(planes)):
                (na, da), (nb, db), (nc, dc) = planes[a], planes[b], planes[c]
                bc, ca, ab = cross(nb, nc), cross(nc, na), cross(na, nb)
                volume = sum(x * y for x, y in zip(na, bc))
                if abs(volume) < 1e-9:
                    continue
                point = tuple((da * x + db * y + dc * z) / volume for x, y, z in zip(bc, ca, ab))
                if all(sum(x * y for x, y in zip(n, point)) <= d + 1e-9 for n, d in planes) and \
                        all(max(abs(x - y) for x, y in zip(point, q)) > 1e-6 for q in corners):
                    corners.append(point)
    positions, normals, uvs, indices = [], [], [], []
    for n, d in planes:
        facet = [q for q in corners if abs(sum(x * y for x, y in zip(n, q)) - d) < 1e-6]
        if len(facet) < 3:
            continue
        center = tuple(sum(q[i] for q in facet) / len(facet) for i in range(3))
        x_axis = normalize(sub(facet[0], center))
        y_axis = cross(n, x_axis)
        facet.sort(key=lambda q: math.atan2(sum(x * y for x, y in zip(sub(q, center), y_axis)),
                                            sum(x * y for x, y in zip(sub(q, center), x_axis))))
        for i in range(1, len(facet) - 1):
            indices += [len(positions), len(positions) + 1, len(positions) + 2]
            positions += [tuple(radius * c for c in q) for q in (facet[0], facet[i], facet[i + 1])]
            normals += [n] * 3
            uvs += [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    return gltf.primitive(positions, normals, uvs, indices, None)


def furnace_camera(gltf, name, target, half_height, distance):
    """A camera on +z looking down -z at `target`, framing `half_height` meters above and below it."""
    camera = gltf._add("cameras", {
        "name": name,
        "type": "perspective",
        "perspective": {"yfov": 2.0 * math.atan(half_height / distance), "znear": 0.01},
    })
    gltf.node("camera", camera=camera, translation=[target[0], target[1], target[2] + distance])


# The white furnace's rows, top to bottom: white metal (F0 = 1, no edge tint), and a dielectric specular layer over a
# white base at specular weights 0, 0.5 and 1 with glass's IOR, plus water's and diamond's at full weight. The same
# families as the numerical white furnace in tests/gpu/StandardBsdfTests.cpp.
WHITE_FURNACE_FAMILIES = [
    ("white metal", {"metallic": 1.0}),
    ("dielectric 0 over white", {"metallic": 0.0, "specular": 0.0, "ior": 1.5}),
    ("dielectric 0.5 over white", {"metallic": 0.0, "specular": 0.5, "ior": 1.5}),
    ("dielectric 1 over white", {"metallic": 0.0, "specular": 1.0, "ior": 1.5}),
    ("water over white", {"metallic": 0.0, "specular": 1.0, "ior": 1.33}),
    ("diamond over white", {"metallic": 0.0, "specular": 1.0, "ior": 2.42}),
]
FURNACE_ROUGHNESS_STEPS = 11  # 0 to 1 in steps of 0.1


def furnace_material(gltf, name, base, roughness, metallic, specular=None, ior=None):
    extensions = {}
    if specular is not None:
        gltf.extensions.add("KHR_materials_specular")
        extensions["KHR_materials_specular"] = {"specularFactor": specular}
    if ior is not None:
        gltf.extensions.add("KHR_materials_ior")
        extensions["KHR_materials_ior"] = {"ior": ior}
    fields = {"extensions": extensions} if extensions else {}
    return gltf.material(name, pbrMetallicRoughness={"baseColorFactor": [base, base, base, 1.0],
                                                     "metallicFactor": metallic, "roughnessFactor": roughness},
                         **fields)


def white_furnace():
    """A grid of white spheres one meter apart: a roughness sweep across, one material family per row. Neighbors see
    each other, which the white furnace allows: every surface reflects all it receives, so radiance 1 everywhere is
    still the solution. They cover little of each other's view, so the tables' small errors barely compound."""
    gltf = Gltf()
    sphere = faceted_sphere(gltf, FURNACE_RADIUS, FURNACE_SUBDIVISIONS)
    rows = len(WHITE_FURNACE_FAMILIES)
    for row, (family, params) in enumerate(WHITE_FURNACE_FAMILIES):
        for step in range(FURNACE_ROUGHNESS_STEPS):
            roughness = step / (FURNACE_ROUGHNESS_STEPS - 1)
            name = f"{family}, roughness {roughness:.1f}"
            material = furnace_material(gltf, name, 1.0, roughness, **params)
            mesh = gltf.mesh(name, [{**sphere, "material": material}])
            gltf.node(name, mesh=mesh, translation=[float(step), float(rows - 1 - row), 0.0])
    # The grid spans 11 x 6 meters with half a meter of margin: an 11:6 image frames it exactly.
    furnace_camera(gltf, "white furnace camera", ((FURNACE_ROUGHNESS_STEPS - 1) / 2.0, (rows - 1) / 2.0, 0.0),
                   rows / 2.0, 20.0)
    gltf.write("white_furnace.gltf")


def gray_furnace():
    """One Lambertian sphere of albedo 0.5, alone: a convex object never sees itself, so it renders 0.5."""
    gltf = Gltf()
    sphere = faceted_sphere(gltf, FURNACE_RADIUS, FURNACE_SUBDIVISIONS)
    material = furnace_material(gltf, "gray lambertian", 0.5, 1.0, 0.0, specular=0.0)
    gltf.node("gray sphere", mesh=gltf.mesh("gray sphere", [{**sphere, "material": material}]))
    furnace_camera(gltf, "gray furnace camera", (0.0, 0.0, 0.0), 0.5, 5.0)
    gltf.write("gray_furnace.gltf")


# The glass furnace's rows, top to bottom: water, glass and diamond, each a roughness sweep from smooth (two deltas) to
# 1 (M10 step 2). Solid glass is KHR_materials_transmission at factor 1 with a KHR_materials_volume thickness.
GLASS_FURNACE_IORS = [1.33, 1.5, 2.4]
GLASS_FURNACE_ROUGHNESS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def glass_furnace():
    """Solid glass spheres in the debug environment, one meter apart. A lossless dielectric in a uniform environment
    of radiance 1 is invisible: the radiance inside is η² (radiance over η² is conserved across the interface), and
    every path leaving the glass carries 1 again. So every sphere renders as 1, through the compensation where it is
    rough and through deltas where it is smooth."""
    gltf = Gltf()
    gltf.extensions.update({"KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_ior"})
    sphere = faceted_sphere(gltf, FURNACE_RADIUS, FURNACE_SUBDIVISIONS)
    rows = len(GLASS_FURNACE_IORS)
    for row, ior in enumerate(GLASS_FURNACE_IORS):
        for column, roughness in enumerate(GLASS_FURNACE_ROUGHNESS):
            name = f"glass {ior}, roughness {roughness:.1f}"
            material = gltf.material(name, pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                                 "metallicFactor": 0.0, "roughnessFactor": roughness},
                                     extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                                 "KHR_materials_volume": {"thicknessFactor": 2.0 * FURNACE_RADIUS},
                                                 "KHR_materials_ior": {"ior": ior}})
            mesh = gltf.mesh(name, [{**sphere, "material": material}])
            gltf.node(name, mesh=mesh, translation=[float(column), float(rows - 1 - row), 0.0])
    columns = len(GLASS_FURNACE_ROUGHNESS)
    furnace_camera(gltf, "glass furnace camera", ((columns - 1) / 2.0, (rows - 1) / 2.0, 0.0), rows / 2.0, 20.0)
    gltf.write("glass_furnace.gltf")


def smooth_sphere():
    """A coarse sphere (80 facets) with smooth vertex normals, white and Lambertian, in the debug environment: near its
    silhouette the interpolated normals lean far from the facets, where the view direction would fall below the shading
    normal's horizon without the shading normal adaptation (decision 0020), and the rim would render black."""
    gltf = Gltf()
    sphere = faceted_sphere(gltf, FURNACE_RADIUS, 1, smooth=True)
    material = furnace_material(gltf, "white lambertian", 1.0, 1.0, 0.0, specular=0.0)
    gltf.node("smooth sphere", mesh=gltf.mesh("smooth sphere", [{**sphere, "material": material}]))
    furnace_camera(gltf, "smooth sphere camera", (0.0, 0.0, 0.0), 0.5, 5.0)
    gltf.write("smooth_sphere.gltf")


def integrating_sphere():
    """The camera inside a closed sphere whose inside is a Lambertian of albedo 0.5 emitting radiance 1 (100 nits,
    stored as 1). Every surface emits Le and reflects a, so radiance Le / (1 - a) = 2 everywhere solves the rendering
    equation, whatever the shape. Paths bounce until Russian roulette ends them, and every facet is a light."""
    gltf = Gltf()
    gltf.extensions.add("KHR_materials_emissive_strength")
    sphere = faceted_sphere(gltf, FURNACE_RADIUS, FURNACE_SUBDIVISIONS, inward=True)
    material = furnace_material(gltf, "glowing gray lambertian", 0.5, 1.0, 0.0, specular=0.0)
    gltf.doc["materials"][material]["emissiveFactor"] = [1.0, 1.0, 1.0]
    gltf.doc["materials"][material]["extensions"]["KHR_materials_emissive_strength"] = {"emissiveStrength": 100.0}
    gltf.node("integrating sphere", mesh=gltf.mesh("integrating sphere", [{**sphere, "material": material}]))
    camera = gltf._add("cameras", {
        "name": "integrating sphere camera",
        "type": "perspective",
        "perspective": {"yfov": math.radians(90.0), "znear": 0.01},
    })
    gltf.node("camera", camera=camera)
    gltf.write("integrating_sphere.gltf")


# --- Validation scenes ------------------------------------------------------------------------------------------------
# Cross-validated against Mitsuba 3 (plan: Reference path tracer > Cross-validation; the design notes,
# "Validation scenes for M4"). Only materials both renderers express identically: Lambertian without a specular layer,
# and white F = 1 conductors. tools/scenes/export_mitsuba.py refuses anything else. Lit only by emitters.


def lambert(gltf, name, color):
    gltf.extensions.add("KHR_materials_specular")
    return gltf.material(name, pbrMetallicRoughness={"baseColorFactor": [*color, 1.0], "metallicFactor": 0.0,
                                                     "roughnessFactor": 1.0},
                         extensions={"KHR_materials_specular": {"specularFactor": 0.0}})


def conductor(gltf, name, roughness):
    """A white conductor: F0 = 1 with no edge tint, so F = 1 at every angle, as Mitsuba's material="none"."""
    return gltf.material(name, pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 1.0,
                                                     "roughnessFactor": roughness})


def brushed_conductor(gltf, name, roughness, strength, degrees):
    """A white conductor whose lobe KHR_materials_anisotropy stretches by `strength`, along the direction `degrees`
    counterclockwise from the tangent; 0 leaves it round."""
    metal = {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 1.0, "roughnessFactor": roughness}
    if strength == 0.0:
        return gltf.material(name, pbrMetallicRoughness=metal)
    gltf.extensions.add("KHR_materials_anisotropy")
    return gltf.material(name, pbrMetallicRoughness=metal,
                         extensions={"KHR_materials_anisotropy": {"anisotropyStrength": strength,
                                                                  "anisotropyRotation": math.radians(degrees)}})


def revolved(gltf, point, columns, rows, material, bone=False):
    """A smooth-shaded surface from point(u, v) -> (position, normal) over u and v in [0, 1], u around it: shared
    vertices, its tangents along u, v running down as glTF's images do. `point` goes counterclockwise seen from
    outside. `bone` binds every vertex to its skin's first joint."""
    positions, normals, uvs, indices = [], [], [], []
    for j in range(rows + 1):
        for i in range(columns + 1):
            position, normal = point(i / columns, j / rows)
            positions.append(position)
            normals.append(normal)
            uvs.append((i / columns, j / rows))
    for j in range(rows):
        for i in range(columns):
            a, b = j * (columns + 1) + i, (j + 1) * (columns + 1) + i
            for triangle in ((a, b, b + 1), (a, b + 1, a + 1)):
                p, q, r = (positions[k] for k in triangle)
                outward = dot(cross(sub(q, p), sub(r, p)), normals[triangle[0]]) > 0.0
                indices += triangle if outward else (triangle[0], triangle[2], triangle[1])
    joints = [(0, 0, 0, 0)] * len(positions) if bone else None
    weights = [(1.0, 0.0, 0.0, 0.0)] * len(positions) if bone else None
    return gltf.primitive(positions, normals, uvs, indices, material, joints, weights)


def emitter(gltf, name, radiance):
    """A black, one-sided emitter of `radiance` in stored units (1.0 = 100 cd/m^2): color times strength in nits."""
    gltf.extensions.update({"KHR_materials_emissive_strength", "KHR_materials_specular"})
    peak = max(radiance)
    return gltf.material(name, pbrMetallicRoughness={"baseColorFactor": [0.0, 0.0, 0.0, 1.0], "metallicFactor": 0.0,
                                                     "roughnessFactor": 1.0},
                         emissiveFactor=[c / peak for c in radiance],
                         extensions={"KHR_materials_emissive_strength": {"emissiveStrength": 100.0 * peak},
                                     "KHR_materials_specular": {"specularFactor": 0.0}})


def box_faces(lo, hi, skip=()):
    """The faces of an axis-aligned box as (name, corners, outward normal), less the named ones."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    faces = {
        "-x": ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (-1, 0, 0)),
        "+x": ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0)),
        "-y": ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0)),
        "+y": ([(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)], (0, 1, 0)),
        "-z": ([(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)], (0, 0, -1)),
        "+z": ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1)),
    }
    return [(name, corners, normal) for name, (corners, normal) in faces.items() if name not in skip]


def quat_from_matrix(m):
    """A unit quaternion (x, y, z, w) from a rotation matrix given as rows."""
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        return ((m[2][1] - m[1][2]) * s, (m[0][2] - m[2][0]) * s, (m[1][0] - m[0][1]) * s, 0.25 / s)
    i = max(range(3), key=lambda k: m[k][k])
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * math.sqrt(1.0 + m[i][i] - m[j][j] - m[k][k])
    q = [0.0, 0.0, 0.0, 0.0]
    q[i] = 0.25 * s
    q[j] = (m[j][i] + m[i][j]) / s
    q[k] = (m[k][i] + m[i][k]) / s
    q[3] = (m[k][j] - m[j][k]) / s
    return tuple(q)


def look_at_camera(gltf, name, eye, target, yfov_degrees, up=(0.0, 1.0, 0.0)):
    """A camera at `eye` looking at `target`: glTF cameras look down their local -z with +y up."""
    forward = normalize(sub(target, eye))
    right = normalize(cross(forward, up))
    true_up = cross(right, forward)
    back = tuple(-c for c in forward)
    rows = [[right[r], true_up[r], back[r]] for r in range(3)]  # columns are the camera's x, y and z axes
    camera = gltf._add("cameras", {
        "name": name,
        "type": "perspective",
        "perspective": {"yfov": math.radians(yfov_degrees), "znear": 0.01},
    })
    gltf.node("camera", camera=camera, translation=list(eye), rotation=list(quat_from_matrix(rows)))


def add_quads(gltf, name, quads):
    """One mesh of planar quads: (corners, facing, material) each."""
    gltf.node(name, mesh=gltf.mesh(name, [quad_primitive(gltf, c, f, m) for c, f, m in quads]))


def thin_wall():
    """A closed room split by a 1 cm partition, 1.4 m of its 2 m height. On the far side, a one-sided emitter lies flat
    facing up, its near edge 2 cm from the partition, and lights the camera's side of the room over the top, by way of
    the ceiling. Below it, a strip faces the partition from 2 cm away: the floor just in front of the partition sees its
    front through the partition, so a shadow ray that slips through (a leak, a bad offset) lights the floor there."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.7, 0.7, 0.7))
    floor = lambert(gltf, "floor", (0.5, 0.45, 0.4))
    partition = lambert(gltf, "partition", (0.6, 0.65, 0.7))
    light = emitter(gltf, "light", (20.0, 18.0, 15.0))
    center = (0.0, 1.0, 0.0)
    room = [(corners, sub(center, centroid([corners])), floor if face == "-y" else walls)
            for face, corners, _ in box_faces((-2.0, 0.0, -2.0), (2.0, 2.0, 2.0))]
    add_quads(gltf, "room", room)
    # Only the partition's faces in the room: its ends and bottom lie against the walls and floor.
    slab = [(corners, normal, partition)
            for _, corners, normal in box_faces((-2.0, 0.0, 0.5), (2.0, 1.4, 0.51), skip=("-x", "+x", "-y"))]
    add_quads(gltf, "partition", slab)
    panel = [(-0.6, 0.3, 0.53), (0.6, 0.3, 0.53), (0.6, 0.3, 1.13), (-0.6, 0.3, 1.13)]
    strip = [(-0.6, 0.02, 0.53), (0.6, 0.02, 0.53), (0.6, 0.28, 0.53), (-0.6, 0.28, 0.53)]
    add_quads(gltf, "light", [(panel, (0, 1, 0), light), (strip, (0, 0, -1), light)])
    # Low and close, looking down at the partition's foot: the floor just in front of it, where a leak would show, covers
    # many pixels.
    look_at_camera(gltf, "thin wall camera", (0.0, 0.35, -0.3), (0.0, 0.0, 0.5), 50.0)
    gltf.write("thin_wall.gltf")


def grazing_emitter():
    """An open floor lit by a long, low emitter strip at one end, tilted 10 degrees down, so the floor receives its
    light at grazing angles and sees it nearly edge on."""
    gltf = Gltf()
    floor = lambert(gltf, "floor", (0.8, 0.8, 0.8))
    light = emitter(gltf, "light", (30.0, 30.0, 30.0))
    add_quads(gltf, "floor", [([(-3.0, 0.0, -3.0), (3.0, 0.0, -3.0), (3.0, 0.0, 3.0), (-3.0, 0.0, 3.0)], (0, 1, 0),
                               floor)])
    tilt = math.radians(10.0)
    facing = (0.0, -math.sin(tilt), math.cos(tilt))
    along = (0.0, math.cos(tilt), math.sin(tilt))  # in the strip's plane, perpendicular to x
    center = (0.0, 0.06, -2.5)
    corners = [tuple(center[i] + (sx * 1.5 if i == 0 else 0.0) + sy * 0.04 * along[i] for i in range(3))
               for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    add_quads(gltf, "light", [(corners, facing, light)])
    look_at_camera(gltf, "grazing camera", (0.0, 1.5, 3.0), (0.0, 0.0, -1.0), 50.0)
    gltf.write("grazing_emitter.gltf")


def tiny_emitter():
    """A 1 m box, open toward the camera, lit by a 1 cm emitter at the ceiling's center, with a rough conductor block
    that shows its small, bright highlight. Fireflies and robustness."""
    gltf = Gltf()
    white = lambert(gltf, "white", (0.75, 0.75, 0.75))
    red = lambert(gltf, "red", (0.7, 0.2, 0.2))
    green = lambert(gltf, "green", (0.2, 0.6, 0.2))
    metal = conductor(gltf, "rough metal", 0.5)
    light = emitter(gltf, "light", (5000.0, 5000.0, 5000.0))
    center = (0.5, 0.5, 0.5)
    colors = {"-x": red, "+x": green}
    room = [(corners, sub(center, centroid([corners])), colors.get(face, white))
            for face, corners, _ in box_faces((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), skip=("-z",))]
    add_quads(gltf, "room", room)
    block = [(corners, normal, metal)
             for _, corners, normal in box_faces((0.55, 0.0, 0.45), (0.85, 0.35, 0.75), skip=("-y",))]
    add_quads(gltf, "block", block)
    bulb = [(0.495, 0.999, 0.495), (0.505, 0.999, 0.495), (0.505, 0.999, 0.505), (0.495, 0.999, 0.505)]
    add_quads(gltf, "light", [(bulb, (0, -1, 0), light)])
    look_at_camera(gltf, "tiny emitter camera", (0.5, 0.5, -1.2), (0.5, 0.5, 0.5), 45.0)
    gltf.write("tiny_emitter.gltf")


def mirror_corridor():
    """Two parallel conductor walls 1 m apart (roughness 0 on the left, 0.3 on the right), 6 m long, over a diffuse
    floor, with an emitter closing the far end. The camera looks across at the near-mirror, so rays bounce between the
    walls, many until the depth cap."""
    gltf = Gltf()
    mirror = conductor(gltf, "mirror", 0.0)
    glossy = conductor(gltf, "glossy metal", 0.3)
    floor = lambert(gltf, "floor", (0.6, 0.5, 0.4))
    light = emitter(gltf, "light", (4.0, 4.0, 4.0))
    add_quads(gltf, "corridor", [
        ([(-0.5, 0.0, 0.0), (-0.5, 0.0, 6.0), (-0.5, 1.5, 6.0), (-0.5, 1.5, 0.0)], (1, 0, 0), mirror),
        ([(0.5, 0.0, 0.0), (0.5, 1.5, 0.0), (0.5, 1.5, 6.0), (0.5, 0.0, 6.0)], (-1, 0, 0), glossy),
        ([(-0.5, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.0, 6.0), (-0.5, 0.0, 6.0)], (0, 1, 0), floor),
    ])
    end = [(-0.5, 0.0, 6.0), (0.5, 0.0, 6.0), (0.5, 1.5, 6.0), (-0.5, 1.5, 6.0)]
    add_quads(gltf, "light", [(end, (0, 0, -1), light)])
    look_at_camera(gltf, "corridor camera", (0.3, 0.8, -0.5), (-0.5, 0.6, 3.0), 60.0)
    gltf.write("mirror_corridor.gltf")


def brushed_metal(name="brushed_metal", stretch=1.0, skinned=False):
    """Anisotropic metal (M10 step 6) in the Cornell room: a cylinder whose lobe stretches along its axis (as metal
    turned on a lathe), a torus, curved both ways, whose lobe stretches around its ring, and a plate on the back wall
    whose lobe stretches 30 degrees from its tangent. Smooth-shaded white conductors, for the Mitsuba cross-validation
    (its roughconductor's alpha_u and alpha_v). With `stretch` 0, the same shapes in ordinary glossy metal
    (glossy_curves): virtual motion on curved surfaces (decision 0237). `skinned` hangs the cylinder and the ring on a
    bone at rest (skinned_curves): the same surfaces, without the static meshes' curvature tensors (decision 0247)."""
    gltf = cornell_box(blocks=False, write=False)
    cylinder = brushed_conductor(gltf, "turned metal", 0.3, 0.8 * stretch, 90.0)
    ring = brushed_conductor(gltf, "brushed ring", 0.4, 0.6 * stretch, 0.0)
    plate = brushed_conductor(gltf, "brushed plate", 0.2, 0.9 * stretch, 30.0)
    cap = lambert(gltf, "cap", (0.5, 0.5, 0.5))

    def side(u, v):
        angle = -2.0 * math.pi * u
        normal = (math.cos(angle), 0.0, math.sin(angle))
        return (0.075 * normal[0], 0.26 * (1.0 - v), 0.075 * normal[2]), normal

    def torus(u, v):
        angle, around = -2.0 * math.pi * u, 2.0 * math.pi * v
        normal = (math.cos(around) * math.cos(angle), -math.sin(around), math.cos(around) * math.sin(angle))
        radius = 0.075
        return (radius * math.cos(angle) + 0.035 * normal[0], 0.035 * normal[1],
                radius * math.sin(angle) + 0.035 * normal[2]), normal

    def place(name, point, columns, rows, material, offset):
        if not skinned:
            gltf.node(name, mesh=gltf.mesh(name, [revolved(gltf, point, columns, rows, material)]), translation=offset)
            return

        def placed(u, v):
            position, normal = point(u, v)
            return tuple(p + o for p, o in zip(position, offset)), normal

        mesh = gltf.mesh(name, [revolved(gltf, placed, columns, rows, material, bone=True)])
        gltf.node(name, mesh=mesh, skin=skin)

    if skinned:
        bone = gltf.node("bone")
        identity = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        skin = gltf._add("skins", {"name": "bone", "joints": [bone], "skeleton": bone,
                                   "inverseBindMatrices": gltf.accessor([identity], "MAT4")})
    place("cylinder", side, 96, 1, cylinder, [0.39, 0.0005, 0.24])
    top = [(-0.053, 0.26, -0.053), (0.053, 0.26, -0.053), (0.053, 0.26, 0.053), (-0.053, 0.26, 0.053)]
    gltf.node("cylinder top", mesh=gltf.mesh("cylinder top", [quad_primitive(gltf, top, (0, 1, 0), cap)]),
              translation=[0.39, 0.0005, 0.24])
    place("ring", torus, 96, 48, ring, [0.16, 0.0365, 0.18])
    # Wider than tall, its texture square on it: 0.25 m of plate to a unit of u and of v. 3 cm off the wall, so its
    # shadow has a penumbra rather than a line of contact. Along that shadow Mitsuba reads about 2% brighter at 128
    # pixels: its shadow rays start 0.14 mm off the wall (the same scene 100 times larger reads 0.7%).
    corners = [(0.45, 0.48, 0.53), (0.1, 0.48, 0.53), (0.1, 0.28, 0.53), (0.45, 0.28, 0.53)]
    gltf.node("plate", mesh=gltf.mesh("plate", [gltf.primitive(
        corners, [(0.0, 0.0, -1.0)] * 4, [(0.0, 0.0), (1.4, 0.0), (1.4, 0.8), (0.0, 0.8)], [0, 2, 1, 0, 3, 2], plate)]))
    gltf.write(f"{name}.gltf")


def stretched_mirrors():
    """Two plates on the back wall of the Cornell room whose lobes are a near-mirror's across the brush and a little
    wider along it: left, roughness 0 stretched by 0.15 (alpha 0 by 0.0225); right, roughness 0.15 stretched by 0.15
    (0.0225 by 0.0445). Primary surface replacement must take neither for a mirror with a round lobe. The brush runs 30
    degrees from the tangent, and the plates reach up to where the camera sees the lamp in them."""
    gltf = cornell_box(blocks=True, write=False)
    for name, roughness, right, left in (("smooth plate", 0.0, 0.5, 0.285), ("near-mirror plate", 0.15, 0.27, 0.055)):
        metal = brushed_conductor(gltf, name, roughness, 0.15, 30.0)
        corners = [(right, 0.53, 0.53), (left, 0.53, 0.53), (left, 0.2, 0.53), (right, 0.2, 0.53)]
        width, height = (right - left) / 0.25, 0.33 / 0.25
        gltf.node(name, mesh=gltf.mesh(name, [gltf.primitive(
            corners, [(0.0, 0.0, -1.0)] * 4, [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)],
            [0, 2, 1, 0, 3, 2], metal)]))
    gltf.write("stretched_mirrors.gltf")


def coated(gltf, name, base, metallic, roughness, weight, coat_roughness):
    """A material under a clear coat (KHR_materials_clearcoat). The base is Lambertian without a specular layer, or a
    white conductor, as the Mitsuba cross-validation takes."""
    gltf.extensions.update({"KHR_materials_clearcoat", "KHR_materials_specular"})
    return gltf.material(name, pbrMetallicRoughness={"baseColorFactor": [*base, 1.0], "metallicFactor": metallic,
                                                     "roughnessFactor": roughness},
                         extensions={"KHR_materials_specular": {"specularFactor": 0.0},
                                     "KHR_materials_clearcoat": {"clearcoatFactor": weight,
                                                                 "clearcoatRoughnessFactor": coat_roughness}})


def clear_coat(pane=False):
    """Clear coats (M10 step 6) in the Cornell room, each over a base Mitsuba has: a red sphere under a smooth coat (a
    delta over a diffuse base), a rough white metal sphere under a glossy coat, and a varnished plate on the back wall
    under a glossy coat of weight 0.7. Smooth-shaded spheres, for the Mitsuba cross-validation (export_mitsuba.py's
    clear coat, written from the extension's formulas).
    With `pane` (coat_under_pane.gltf), an orange thin glass pane hangs under the light, so the light the smooth coat
    mirrors is seen through it, tinted."""
    gltf = cornell_box(blocks=False, write=False)
    radius = 0.1
    sphere = faceted_sphere(gltf, radius, 4, smooth=True)
    paint = coated(gltf, "red paint", (0.55, 0.06, 0.04), 0.0, 1.0, 1.0, 0.0)
    metal = coated(gltf, "lacquered metal", (1.0, 1.0, 1.0), 1.0, 0.6, 1.0, 0.25)
    varnish = coated(gltf, "varnished wood", (0.45, 0.25, 0.1), 0.0, 1.0, 0.7, 0.15)
    for name, material, x, z in (("painted sphere", paint, 0.39, 0.24), ("lacquered sphere", metal, 0.16, 0.18)):
        gltf.node(name, mesh=gltf.mesh(name, [{**sphere, "material": material}]), translation=[x, radius + 0.001, z])
    corners = [(0.45, 0.48, 0.53), (0.1, 0.48, 0.53), (0.1, 0.28, 0.53), (0.45, 0.28, 0.53)]
    gltf.node("plate", mesh=gltf.mesh("plate", [quad_primitive(gltf, corners, (0, 0, -1), varnish)]))
    if pane:
        gltf.extensions.update({"KHR_materials_transmission", "KHR_materials_ior"})
        glass = gltf.material("orange pane", pbrMetallicRoughness={"baseColorFactor": [0.9, 0.35, 0.1, 1.0],
                                                                   "metallicFactor": 0.0, "roughnessFactor": 0.0},
                              doubleSided=True, extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                                            "KHR_materials_ior": {"ior": 1.5}})
        corners = [(0.1, 0.45, 0.1), (0.1, 0.45, 0.45), (0.45, 0.45, 0.45), (0.45, 0.45, 0.1)]
        gltf.node("pane", mesh=gltf.mesh("pane", [quad_primitive(gltf, corners, (0, -1, 0), glass)]))
    gltf.write("coat_under_pane.gltf" if pane else "clear_coat.gltf")


def coat_mirrors():
    """What a smooth clear coat mirrors (decision 0252): black paint under one, as a floor, in front of two things a
    reflection can lose. Left, a light fixture's model as the Backrooms have it: a receive-only white panel lit
    point-blank by a light-only quad, one of 41, so few light samples find it. Right, a wall of 5 cm stripes
    whose albedos differ by a fifth, a pattern faint enough for a filter to take for noise, lit by a light-only quad.
    The camera looks down at the floor between, where both show in the coat alone."""
    gltf = Gltf()
    paint = coated(gltf, "black paint", (0.0, 0.0, 0.0), 0.0, 1.0, 1.0, 0.0)
    add_quads(gltf, "floor", [([(0.0, 0.0, -2.0), (4.0, 0.0, -2.0), (4.0, 0.0, 2.0), (0.0, 0.0, 2.0)], (0, 1, 0), paint)])
    panel = lambert(gltf, "receive panel", (0.9, 0.9, 0.9))
    gltf.doc["materials"][panel]["extras"] = {"receiveOnly": True}
    add_quads(gltf, "panel", [([(0.0, 0.3, 0.2), (0.0, 0.3, 1.0), (0.0, 0.9, 1.0), (0.0, 0.9, 0.2)], (1, 0, 0), panel)])
    light = emitter(gltf, "light-only quad", (100.0, 100.0, 100.0))
    dim = emitter(gltf, "far quads", (10.0, 10.0, 10.0))
    gltf.doc["materials"][light]["extras"] = {"lightOnly": True}
    gltf.doc["materials"][dim]["extras"] = {"lightOnly": True}
    add_quads(gltf, "quad", [([(0.02, 0.95, 0.3), (0.32, 0.95, 0.3), (0.32, 0.95, 0.9), (0.02, 0.95, 0.9)],
                              (0, -1, 0), light)])
    add_quads(gltf, "wall light", [([(1.5, 1.6, -1.0), (1.5, 1.6, -0.2), (1.5, 2.4, -0.2), (1.5, 2.4, -1.0)],
                                    (-1, 0, 0), dim)])
    far = []
    for i in range(39):
        x, z = 0.5 + 0.25 * (i % 13), 3.0 + 0.25 * (i // 13)
        far.append(([(x, 2.5, z), (x + 0.1, 2.5, z), (x + 0.1, 2.5, z + 0.1), (x, 2.5, z + 0.1)], (0, -1, 0), dim))
    add_quads(gltf, "far quads", far)
    stripes = [lambert(gltf, "light stripe", (0.5, 0.5, 0.5)), lambert(gltf, "dark stripe", (0.4, 0.4, 0.4))]
    walls = []
    for i in range(24):
        z = -1.2 + 0.05 * i
        walls.append(([(0.0, 0.0, z), (0.0, 0.0, z + 0.05), (0.0, 1.2, z + 0.05), (0.0, 1.2, z)], (1, 0, 0),
                      stripes[i % 2]))
    add_quads(gltf, "striped wall", walls)
    look_at_camera(gltf, "camera", (2.2, 0.8, 0.0), (0.9, 0.0, 0.0), 45.0)
    gltf.write("coat_mirrors.gltf")


def coat_parallax():
    """A smooth clear coat over black paint, as a floor, that mirrors a black post hanging in front of a lit wall and
    the light-only quad that lights it (decision 0255). The post's reflection moves over the wall's as the camera
    strafes along z, and the quad shows in the coat alone: no ray but the coat's own finds it."""
    gltf = Gltf()
    paint = coated(gltf, "black paint", (0.0, 0.0, 0.0), 0.0, 1.0, 1.0, 0.0)
    wall = lambert(gltf, "wall", (0.8, 0.8, 0.8))
    black = lambert(gltf, "black post", (0.0, 0.0, 0.0))
    light = emitter(gltf, "light-only quad", (20.0, 20.0, 20.0))
    gltf.doc["materials"][light]["extras"] = {"lightOnly": True}
    add_quads(gltf, "floor", [([(0.0, 0.0, -2.0), (4.0, 0.0, -2.0), (4.0, 0.0, 2.0), (0.0, 0.0, 2.0)], (0, 1, 0), paint)])
    add_quads(gltf, "wall", [([(0.0, 0.0, -2.0), (0.0, 0.0, 2.0), (0.0, 2.0, 2.0), (0.0, 2.0, -2.0)], (1, 0, 0), wall)])
    add_quads(gltf, "quad", [([(0.6, 2.0, 0.4), (1.0, 2.0, 0.4), (1.0, 2.0, 0.8), (0.6, 2.0, 0.8)], (0, -1, 0), light)])
    gltf.node("post", mesh=box_mesh(gltf, "post", (1.0, 0.3, -0.08), (1.1, 1.2, 0.08), black))
    look_at_camera(gltf, "camera", (3.0, 1.0, 0.0), (1.4, 0.0, 0.0), 55.0)
    gltf.write("coat_parallax.gltf")


def coat_views():
    """A smooth clear coat every way the camera sees one sharply (decision 0255), lit by light-only quads: a coated floor
    and two coated spheres, seen directly, in each other's coats, in a perfect mirror on the left, through a slab of
    solid glass in the middle, and through a thin pane on the right, which also reflect them."""
    gltf = Gltf()
    gltf.extensions.update({"KHR_materials_transmission", "KHR_materials_ior", "KHR_materials_specular"})
    paint = coated(gltf, "gray paint", (0.3, 0.3, 0.3), 0.0, 1.0, 1.0, 0.0)
    red = coated(gltf, "red paint", (0.5, 0.05, 0.04), 0.0, 1.0, 1.0, 0.0)
    wall = lambert(gltf, "wall", (0.6, 0.6, 0.6))
    mirror = conductor(gltf, "mirror", 0.0)
    clear = {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.0}
    glass = {"KHR_materials_transmission": {"transmissionFactor": 1.0}, "KHR_materials_ior": {"ior": 1.5}}
    solid = gltf.material("solid glass", pbrMetallicRoughness=clear, extensions={
        **glass, "KHR_materials_volume": {"thicknessFactor": 0.1}})
    gltf.extensions.add("KHR_materials_volume")
    pane = gltf.material("pane", pbrMetallicRoughness=clear, extensions=glass, doubleSided=True)
    light = emitter(gltf, "light-only quad", (12.0, 12.0, 12.0))
    gltf.doc["materials"][light]["extras"] = {"lightOnly": True}
    add_quads(gltf, "floor", [([(0.0, 0.0, -2.0), (4.0, 0.0, -2.0), (4.0, 0.0, 2.0), (0.0, 0.0, 2.0)], (0, 1, 0), paint)])
    add_quads(gltf, "wall", [([(0.0, 0.0, -2.0), (0.0, 0.0, 2.0), (0.0, 2.0, 2.0), (0.0, 2.0, -2.0)], (1, 0, 0), wall)])
    # Facing the camera, which stands at +x: its left is +z.
    add_quads(gltf, "mirror", [([(0.4, 0.05, 0.5), (0.4, 0.05, 1.3), (0.4, 1.1, 1.3), (0.4, 1.1, 0.5)], (1, 0, 0), mirror)])
    gltf.node("slab", mesh=box_mesh(gltf, "slab", (1.7, 0.05, -0.2), (1.8, 0.7, 0.2), solid))
    add_quads(gltf, "pane", [([(1.6, 0.05, -1.0), (1.6, 0.05, -0.4), (1.7, 0.8, -0.4), (1.7, 0.8, -1.0)], (1, 0, 0), pane)])
    quads = [([(x, 1.8, z), (x + 0.4, 1.8, z), (x + 0.4, 1.8, z + 0.4), (x, 1.8, z + 0.4)], (0, -1, 0), light)
             for x, z in ((0.7, -0.9), (0.7, 0.0), (0.7, 0.9), (1.9, -0.5), (1.9, 0.5))]
    add_quads(gltf, "quads", quads)
    sphere = faceted_sphere(gltf, 0.25, 4, smooth=True)
    for name, x, z in (("middle sphere", 1.1, 0.0), ("left sphere", 1.3, 0.75), ("right sphere", 1.1, -0.7)):
        gltf.node(name, mesh=gltf.mesh(name, [{**sphere, "material": red}]), translation=[x, 0.251, z])
    look_at_camera(gltf, "camera", (3.4, 0.9, 0.0), (1.0, 0.35, 0.0), 42.0)
    gltf.write("coat_views.gltf")


def many_lights():
    """Three 4 m rooms in a row, joined by doorways at opposite ends of their partitions, so from the middle room the
    side rooms are mostly behind walls. Each room's ceiling holds a 5 x 5 grid of small panels at three powers (a factor
    of 10 apart, by a fixed pattern), and four sconces on its long walls face into it: 174 emitter triangles, almost all
    of them unable to light any given point. The camera stands in the middle room, looking through the doorway into the
    right one. Light BVH selection and PDF bugs (plan: Validation scenes)."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.7, 0.7, 0.7))
    floor = lambert(gltf, "floor", (0.5, 0.45, 0.4))
    partition = lambert(gltf, "partition", (0.6, 0.65, 0.7))
    lights = [emitter(gltf, "dim panel", (6.0, 5.0, 4.0)),
              emitter(gltf, "panel", (20.0, 20.0, 20.0)),
              emitter(gltf, "bright panel", (60.0, 55.0, 45.0))]
    sconce = emitter(gltf, "sconce", (40.0, 25.0, 12.0))
    lo, hi = (-6.0, 0.0, -2.0), (6.0, 2.5, 2.0)
    center = (0.0, 1.25, 0.0)
    shell = [(corners, sub(center, centroid([corners])), floor if face == "-y" else walls)
             for face, corners, _ in box_faces(lo, hi)]
    add_quads(gltf, "shell", shell)
    # Partitions 10 cm thick at x = -2 and x = +2, each with a 1 m by 2 m doorway, at opposite ends.
    slabs = []
    for x, (d0, d1) in ((-2.0, (0.4, 1.4)), (2.0, (-1.4, -0.4))):
        x0, x1 = x - 0.05, x + 0.05
        pieces = [((x0, 0.0, -2.0), (x1, 2.5, d0), ("-y", "+y", "-z")),
                  ((x0, 0.0, d1), (x1, 2.5, 2.0), ("-y", "+y", "+z")),
                  ((x0, 2.0, d0), (x1, 2.5, d1), ("+y", "-z", "+z"))]
        for piece_lo, piece_hi, skip in pieces:
            slabs += [(corners, normal, partition) for _, corners, normal in box_faces(piece_lo, piece_hi, skip=skip)]
    add_quads(gltf, "partitions", slabs)
    panels = []
    half = 0.06
    for room, cx in enumerate((-4.0, 0.0, 4.0)):
        for i in range(5):
            for j in range(5):
                x, z = cx + 0.7 * (i - 2), 0.7 * (j - 2)
                y = 2.499
                corners = [(x - half, y, z - half), (x + half, y, z - half), (x + half, y, z + half),
                           (x - half, y, z + half)]
                panels.append((corners, (0, -1, 0), lights[(7 * i + 3 * j + room) % 3]))
        # Sconces on the long walls, 1 mm off them, facing into the room.
        for sx, wall_z, facing in ((-1.0, -1.999, (0, 0, 1)), (1.0, -1.999, (0, 0, 1)),
                                   (-1.0, 1.999, (0, 0, -1)), (1.0, 1.999, (0, 0, -1))):
            x = cx + sx
            corners = [(x - 0.1, 1.55, wall_z), (x + 0.1, 1.55, wall_z), (x + 0.1, 1.65, wall_z),
                       (x - 0.1, 1.65, wall_z)]
            panels.append((corners, facing, sconce))
    add_quads(gltf, "lights", panels)
    look_at_camera(gltf, "many lights camera", (-1.4, 1.5, 1.6), (2.0, 1.0, -0.9), 70.0)
    gltf.write("many_lights.gltf")


# The textured emitter's image: 64 x 32 texels, black but for a white block and a red one. Both are aligned to BC7's
# 4 x 4 blocks, in colors BC7 stores exactly, so the engine's BC7 texture emits what Mitsuba's PNG does: the encoder's
# mode 6 shares one low bit across an endpoint's R, G, B and A (alpha is 255), so pure red (255, 0, 0) comes out as
# R = 254, 0.9% dimmer in linear, while (255, 85, 85), all odd, is exact. Its G and B stay well above 0: the GPU decodes
# sRGB to about 1/65535, which makes code 1 (linear 3.0e-4) 0.5% bright, past the image test's precision floor. Each cell of the screen's 8 x 4 grid covers 8 x 8 texels; the blocks start and end halfway
# through cells, so some triangles are lit over part of their footprint.
SCREEN_IMAGE_SIZE = (64, 32)
SCREEN_WHITE = ((12, 28), (4, 20))  # texel x range, y range (rows from the top)
SCREEN_RED = ((44, 52), (16, 28))


def screen_pixel(x, y):
    for (x0, x1), (y0, y1), color in ((*SCREEN_WHITE, (255, 255, 255)), (*SCREEN_RED, (255, 85, 85))):
        if x0 <= x < x1 and y0 <= y < y1:
            return color
    return (0, 0, 0)


def grid_primitive(gltf, top_left, right, down, cells, facing, material):
    """A planar grid of cells[0] x cells[1] quads, from `top_left` along `right` and `down`, as one primitive. UVs run
    from (0, 0) at the top left to (1, 1) at the bottom right, as glTF's image space does, and triangles are wound so
    the geometric normal points along `facing`."""
    nx, ny = cells
    positions, uvs = [], []
    for j in range(ny + 1):
        for i in range(nx + 1):
            positions.append(tuple(top_left[k] + right[k] * i / nx + down[k] * j / ny for k in range(3)))
            uvs.append((i / nx, j / ny))
    normal = normalize(cross(right, down))
    flip = dot(normal, facing) < 0
    if flip:
        normal = tuple(-c for c in normal)
    indices = []
    for j in range(ny):
        for i in range(nx):
            a, b = j * (nx + 1) + i, j * (nx + 1) + i + 1
            c, d = b + nx + 1, a + nx + 1
            indices += [a, c, b, a, d, c] if flip else [a, b, c, a, c, d]
    return gltf.primitive(positions, [normal] * len(positions), uvs, indices, material)


def textured_emitter():
    """A closed 4 m room lit only by a 2 m x 1 m screen on its back wall: a one-sided emitter whose emission texture is
    mostly black (SCREEN_IMAGE_SIZE and its blocks above). The screen is one primitive of 64 triangles; most cover only
    black texels and get zero power, which leaves their faint filtered edges to BSDF sampling. Emission texture lookup
    and power estimation (plan: Validation scenes)."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.7, 0.7, 0.7))
    floor = lambert(gltf, "floor", (0.5, 0.45, 0.4))
    gltf.extensions.update({"KHR_materials_emissive_strength", "KHR_materials_specular"})
    image = gltf.texture(png(*SCREEN_IMAGE_SIZE, 3, screen_pixel))
    # Stored radiance 30 (3000 cd/m^2) where the image is white.
    screen = gltf.material("screen", pbrMetallicRoughness={"baseColorFactor": [0.0, 0.0, 0.0, 1.0],
                                                           "metallicFactor": 0.0, "roughnessFactor": 1.0},
                           emissiveFactor=[1.0, 1.0, 1.0], emissiveTexture={"index": image},
                           extensions={"KHR_materials_emissive_strength": {"emissiveStrength": 3000.0},
                                       "KHR_materials_specular": {"specularFactor": 0.0}})
    center = (0.0, 1.25, 0.0)
    room = [(corners, sub(center, centroid([corners])), floor if face == "-y" else walls)
            for face, corners, _ in box_faces((-2.0, 0.0, -2.0), (2.0, 2.5, 2.0))]
    add_quads(gltf, "room", room)
    # Seen from the camera (looking along +z), the image's left edge is at x = +1.
    gltf.node("screen", mesh=gltf.mesh("screen", [
        grid_primitive(gltf, (1.0, 1.9, 1.999), (-2.0, 0.0, 0.0), (0.0, -1.0, 0.0), (8, 4), (0, 0, -1), screen)]))
    look_at_camera(gltf, "textured emitter camera", (0.6, 1.3, -1.8), (0.0, 0.9, 2.0), 65.0)
    gltf.write("textured_emitter.gltf")


def light_groups():
    """A closed 4 m room lit by two ceiling lamps and a wall sconce in two light groups (plan: Light groups). The lamps
    are one mesh with one material, so only their groups tell them apart: the left lamp's node names "left", and the
    right lamp's group "right" comes from its parent fixture node, which the cooker's consumers inherit. The sconce, a
    second warm material on the left wall, is in "left" too."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.7, 0.7, 0.7))
    floor = lambert(gltf, "floor", (0.5, 0.45, 0.4))
    lamp_light = emitter(gltf, "lamp", (20.0, 20.0, 20.0))
    sconce_light = emitter(gltf, "sconce", (30.0, 18.0, 8.0))
    center = (0.0, 1.25, 0.0)
    room = [(corners, sub(center, centroid([corners])), floor if face == "-y" else walls)
            for face, corners, _ in box_faces((-2.0, 0.0, -2.0), (2.0, 2.5, 2.0))]
    add_quads(gltf, "room", room)
    half = 0.15
    lamp = gltf.mesh("lamp", [quad_primitive(gltf, [(-half, 0.0, -half), (half, 0.0, -half), (half, 0.0, half),
                                                     (-half, 0.0, half)], (0, -1, 0), lamp_light)])
    # The camera looks along +z, so the viewer's left is +x.
    gltf.node("left lamp", mesh=lamp, translation=[1.0, 2.499, 0.0], extras={"lightGroup": "left"})
    right_lamp = gltf.node("right lamp", root=False, mesh=lamp)
    gltf.node("right fixture", children=[right_lamp], translation=[-1.0, 2.499, 0.0], extras={"lightGroup": "right"})
    sconce = gltf.mesh("sconce", [quad_primitive(gltf, [(1.999, 1.45, 0.4), (1.999, 1.45, 0.6),
                                                        (1.999, 1.55, 0.6), (1.999, 1.55, 0.4)], (-1, 0, 0),
                                                 sconce_light)])
    gltf.node("sconce", mesh=sconce, extras={"lightGroup": "left"})
    look_at_camera(gltf, "light groups camera", (0.0, 1.3, -1.8), (0.0, 1.6, 2.0), 70.0)
    gltf.write("light_groups.gltf")


def streamed_lamp():
    """A third ceiling lamp for light_groups' room, alone in its package, in the room's coordinates: loading and unloading
    it adds and removes light as a light group switching would, but through the package set (M7)."""
    gltf = Gltf()
    light = emitter(gltf, "streamed lamp", (30.0, 30.0, 30.0))
    half = 0.15
    lamp = gltf.mesh("streamed lamp", [quad_primitive(gltf, [(-half, 0.0, -half), (half, 0.0, -half),
                                                              (half, 0.0, half), (-half, 0.0, half)], (0, -1, 0),
                                                       light)])
    gltf.node("streamed lamp", mesh=lamp, translation=[0.0, 2.499, 1.0])
    gltf.write("streamed_lamp.gltf")


def profiled_emitter(gltf, name, radiance, inner, outer, double_sided=False):
    """An emitter whose emission is narrowed by a profile (plan: Emission profiles): full within `inner` degrees of
    the emitting face's normal, none past `outer`, as the Blender material's custom properties carry it."""
    material = emitter(gltf, name, radiance)
    gltf.doc["materials"][material]["extras"] = {"emissionInnerAngle": inner, "emissionOuterAngle": outer}
    if double_sided:
        gltf.doc["materials"][material]["doubleSided"] = True
    return material


def oriented_quad(center, facing, half_width, half_height):
    """A quad's corners around `center`, in the plane facing `facing`, its width along the horizontal."""
    facing = normalize(facing)
    across = normalize(cross((0.0, 1.0, 0.0), facing)) if abs(facing[1]) < 0.99 else (1.0, 0.0, 0.0)
    up = cross(facing, across)
    return [tuple(center[k] + sx * half_width * across[k] + sy * half_height * up[k] for k in range(3))
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def spotlight():
    """A closed 4 m room lit by a 20 cm spotlight with a 15/35 degree profile, high on the front wall's side and tilted
    30 degrees from straight down toward the back wall, so its pool falls on the floor and climbs the back wall; and a
    small two-sided panel by the left wall with a wide 0/60 degree profile on both faces. Profile evaluation, its power
    estimate and the light BVH's cone bounds (plan: Validation scenes). Mitsuba has no profile, so this scene joins the
    estimator consistency tests instead of the image tier."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.7, 0.7, 0.7))
    floor = lambert(gltf, "floor", (0.5, 0.45, 0.4))
    spot = profiled_emitter(gltf, "spot", (300.0, 280.0, 240.0), 15.0, 35.0)
    panel = profiled_emitter(gltf, "panel", (20.0, 30.0, 40.0), 0.0, 60.0, double_sided=True)
    center = (0.0, 1.25, 0.0)
    room = [(corners, sub(center, centroid([corners])), floor if face == "-y" else walls)
            for face, corners, _ in box_faces((-2.0, 0.0, -2.0), (2.0, 2.5, 2.0))]
    add_quads(gltf, "room", room)
    tilt = math.radians(30.0)
    spot_facing = (0.0, -math.cos(tilt), math.sin(tilt))
    add_quads(gltf, "spot", [(oriented_quad((0.0, 2.3, -1.0), spot_facing, 0.1, 0.1), spot_facing, spot)])
    # Its faces look along +z and -z, across the room's width.
    add_quads(gltf, "panel", [(oriented_quad((1.5, 1.2, 0.5), (0.0, 0.0, 1.0), 0.15, 0.1), (0, 0, 1), panel)])
    look_at_camera(gltf, "spotlight camera", (-1.5, 1.6, -1.8), (0.4, 0.6, 1.2), 70.0)
    gltf.write("spotlight.gltf")


def moving_lights():
    """A closed 4 m room with emitters that move (plan: Moving lights): a 20 cm emissive cube carried by an animated
    parent node across the room and turned a quarter turn, a 2 m emissive bar skinned to two joints that bends a
    quarter turn (skinned_bar's geometry), and a static ceiling panel. One clip, "move", over one second, drives both.
    The light BVH is built in the rest pose; its refit must follow the cube and the bar."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.7, 0.7, 0.7))
    floor = lambert(gltf, "floor", (0.5, 0.45, 0.4))
    glow = emitter(gltf, "glow", (40.0, 30.0, 20.0))
    bar_light = emitter(gltf, "bar light", (2.0, 4.0, 6.0))
    panel_light = emitter(gltf, "panel", (15.0, 15.0, 15.0))
    center = (0.0, 1.25, 0.0)
    room = [(corners, sub(center, centroid([corners])), floor if face == "-y" else walls)
            for face, corners, _ in box_faces((-2.0, 0.0, -2.0), (2.0, 2.5, 2.0))]
    add_quads(gltf, "room", room)
    panel = [(-0.2, 2.499, -0.2), (0.2, 2.499, -0.2), (0.2, 2.499, 0.2), (-0.2, 2.499, 0.2)]
    add_quads(gltf, "panel", [(panel, (0, -1, 0), panel_light)])

    # The cube, 20 cm, outward-facing, on a carrier that moves from (-1.2, 0.6, 0.8) to (1.2, 1.4, -0.4) and turns.
    cube = [(corners, normal, glow) for _, corners, normal in box_faces((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))]
    cube_mesh = gltf.mesh("glow cube", [quad_primitive(gltf, c, f, m) for c, f, m in cube])
    cube_node = gltf.node("glow cube", root=False, mesh=cube_mesh)
    carrier = gltf.node("carrier", children=[cube_node], translation=[-1.2, 0.6, 0.8])

    # The bar, as skinned_bar builds it, standing on the floor at x = 0.5, z = 1: 0.2 x 2 x 0.2 m along +y.
    segments, half = 8, 0.1
    positions, normals, uvs, indices, joints, weights = [], [], [], [], [], []
    sides = [((1, 0, 0), (0, 0, -1)), ((0, 0, 1), (1, 0, 0)), ((-1, 0, 0), (0, 0, 1)), ((0, 0, -1), (-1, 0, 0))]
    for normal, tangent in sides:
        base = len(positions)
        for ring in range(segments + 1):
            y = 2.0 * ring / segments
            tip = min(max((y - 0.75) / 0.5, 0.0), 1.0)
            for edge in (-1.0, 1.0):
                offset = (0.5, y, 1.0)  # bind positions in place: the root joint stands at (0.5, 0, 1)
                positions.append(tuple(half * normal[i] + edge * half * tangent[i] + offset[i] for i in range(3)))
                normals.append(tuple(float(c) for c in normal))
                uvs.append(((edge + 1.0) / 2.0, ring / segments))
                joints.append((0, 1, 0, 0))
                weights.append((1.0 - tip, tip, 0.0, 0.0))
        for ring in range(segments):
            a, b = base + 2 * ring, base + 2 * ring + 1
            c, d = a + 2, b + 2
            indices += [a, b, d, a, d, c]
    bar_mesh = gltf.mesh("bar", [gltf.primitive(positions, normals, uvs, indices, bar_light, joints, weights)])
    tip_joint = gltf.node("bone tip", root=False, translation=[0.0, 1.0, 0.0])
    root_joint = gltf.node("bone root", children=[tip_joint], translation=[0.5, 0.0, 1.0])
    root_inverse = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.5, 0.0, -1.0, 1.0)
    tip_inverse = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.5, -1.0, -1.0, 1.0)
    skin = gltf._add("skins", {
        "name": "bar skin",
        "joints": [root_joint, tip_joint],
        "skeleton": root_joint,
        "inverseBindMatrices": gltf.accessor([root_inverse, tip_inverse], "MAT4"),
    })
    gltf.node("bar", mesh=bar_mesh, skin=skin)

    times = gltf.accessor([0.0, 1.0], "SCALAR", bounds=True)
    gltf._add("animations", {
        "name": "move",
        "samplers": [
            {"input": times, "output": gltf.accessor([(-1.2, 0.6, 0.8), (1.2, 1.4, -0.4)], "VEC3"),
             "interpolation": "LINEAR"},
            {"input": times, "output": gltf.accessor([(0.0, 0.0, 0.0, 1.0), quat_axis_angle((0, 1, 0), 90.0)],
                                                     "VEC4"), "interpolation": "LINEAR"},
            {"input": times, "output": gltf.accessor([(0.0, 0.0, 0.0, 1.0), quat_axis_angle((0, 0, 1), 90.0)],
                                                     "VEC4"), "interpolation": "LINEAR"},
        ],
        "channels": [
            {"sampler": 0, "target": {"node": carrier, "path": "translation"}},
            {"sampler": 1, "target": {"node": carrier, "path": "rotation"}},
            {"sampler": 2, "target": {"node": tip_joint, "path": "rotation"}},
        ],
    })
    look_at_camera(gltf, "moving lights camera", (0.0, 1.4, -1.9), (0.0, 1.0, 1.0), 75.0)
    gltf.write("moving_lights.gltf")


# The shadow terminator (plan: Shadow terminator; decision 0028): the coarse sphere's vertex normals are the true
# sphere's, so its interpolated normal at a point P on a facet is P / |P|, and with the panel small and far a pixel's
# direct light follows that normal's cosine to the light. Without the terminator offset, the facets straddling the
# terminator shadow each other in triangle-shaped wedges. tests/gpu/RestirTests.cpp reads these values.
TERMINATOR_SPHERE_RADIUS = 0.4
TERMINATOR_LIGHT_DISTANCE = 4.0  # the panel's center on +x, facing the sphere's center
TERMINATOR_LIGHT_SIZE = 0.2      # the panel's side, in meters
TERMINATOR_LIGHT_RADIANCE = 200.0  # stored units, white
TERMINATOR_ALBEDO = 0.8


def terminator_sphere():
    """A coarse sphere (80 facets) with smooth vertex normals, white and Lambertian, lit by a small square panel on +x
    and seen from +z, so the terminator runs down the middle of the image."""
    gltf = Gltf()
    material = lambert(gltf, "sphere", (TERMINATOR_ALBEDO,) * 3)
    sphere = faceted_sphere(gltf, TERMINATOR_SPHERE_RADIUS, 1, smooth=True)
    gltf.node("terminator sphere", mesh=gltf.mesh("terminator sphere", [{**sphere, "material": material}]))
    light = emitter(gltf, "panel", (TERMINATOR_LIGHT_RADIANCE,) * 3)
    x, half = TERMINATOR_LIGHT_DISTANCE, TERMINATOR_LIGHT_SIZE / 2.0
    panel = [(x, -half, -half), (x, half, -half), (x, half, half), (x, -half, half)]
    add_quads(gltf, "panel", [(panel, (-1, 0, 0), light)])
    furnace_camera(gltf, "terminator sphere camera", (0.0, 0.0, 0.0), 0.5, 5.0)
    gltf.write("terminator_sphere.gltf")


# Decision 0050: a near-mirror sees a large emitter only by reflection, and only near its rim, where the reflected
# directions graze the facets: within the terminator offset's cutoff of their horizon. There only BSDF sampling finds
# the narrow lobe's light (light sampling spreads its points over the whole panel), so ReSTIR's BSDF candidates must
# cover those directions. tests/gpu/RestirTests.cpp reads these values.
GRAZING_MIRROR_ROUGHNESS = 0.1      # GGX alpha 0.01, a near-mirror (below passes.RestirCommon's kNearMirrorAlpha)
GRAZING_MIRROR_PANEL_Z = -1.5       # the panel behind the sphere, facing the camera
GRAZING_MIRROR_PANEL_HALF = 2.0     # the panel's half side, in meters
GRAZING_MIRROR_RADIANCE = 1.0       # stored units, white


def grazing_mirror():
    """terminator_sphere's coarse sphere (80 facets, smooth vertex normals) as a white near-mirror conductor, seen from
    +z in front of a large panel, so the panel shows only in a ring of grazing reflections near the rim."""
    gltf = Gltf()
    mirror = conductor(gltf, "near-mirror", GRAZING_MIRROR_ROUGHNESS)
    sphere = faceted_sphere(gltf, TERMINATOR_SPHERE_RADIUS, 1, smooth=True)
    gltf.node("grazing mirror sphere", mesh=gltf.mesh("grazing mirror sphere", [{**sphere, "material": mirror}]))
    light = emitter(gltf, "panel", (GRAZING_MIRROR_RADIANCE,) * 3)
    z, half = GRAZING_MIRROR_PANEL_Z, GRAZING_MIRROR_PANEL_HALF
    panel = [(-half, -half, z), (half, -half, z), (half, half, z), (-half, half, z)]
    add_quads(gltf, "panel", [(panel, (0, 0, 1), light)])
    furnace_camera(gltf, "grazing mirror camera", (0.0, 0.0, 0.0), 0.45, 2.0)
    gltf.write("grazing_mirror.gltf")


# --- Sponza's lighting overlay ----------------------------------------------------------------------------------------
# Decision 0018: our own lights beside the downloaded Sponza, loaded as a second package (decision 0019), so Sponza
# itself is never modified or redistributed. Positions are in Sponza's scene space (meters, after its 0.008 root
# scale), from ray casts against its triangles on 2026-10-07: the courtyard floor is at y = 0; ground-floor arcades run
# along both long sides at |z| 2.5 to 5 m under vaults about 3.0 m high; the upper galleries span 3.3 to about 6.8 m;
# the courtyard is open to the sky over x -7.5 to 6.5 m, z -1.75 to 0.75 m, between roofs 10.4 to 11.4 m high.

SPONZA_SKYLIGHT = {"x": (-8.0, 7.0), "z": (-2.5, 1.5), "y": 11.5}
SPONZA_LANTERN_XS = [-8.75 + 2.5 * k for k in range(8)]  # one per arch bay
SPONZA_LANTERN_ROWS = [(2.3, -3.75), (2.3, 3.75), (5.5, -3.75), (5.5, 3.75)]  # (height, z): both floors, both sides
SPONZA_LANTERN_SIZE = 0.15


def sponza_lights():
    """A skylight panel capping the courtyard like an atrium rooflight (overcast daylight, about 3000 cd/m²), and warm
    lantern cubes (about 2000 cd/m²) hanging in the middle of every arcade bay on both floors."""
    gltf = Gltf()
    sky = emitter(gltf, "skylight", (25.5, 27.6, 30.0))
    lantern = emitter(gltf, "lantern", (20.0, 15.0, 9.0))
    (x0, x1), (z0, z1), y = SPONZA_SKYLIGHT["x"], SPONZA_SKYLIGHT["z"], SPONZA_SKYLIGHT["y"]
    add_quads(gltf, "skylight", [([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], (0, -1, 0), sky)])
    half = SPONZA_LANTERN_SIZE / 2.0
    cube = [(corners, normal, lantern)
            for _, corners, normal in box_faces((-half, -half, -half), (half, half, half))]
    mesh = gltf.mesh("lantern", [quad_primitive(gltf, c, f, m) for c, f, m in cube])
    for height, z in SPONZA_LANTERN_ROWS:
        for x in SPONZA_LANTERN_XS:
            gltf.node(f"lantern ({x:+.2f}, {height:.1f}, {z:+.2f})", mesh=mesh, translation=[x, height, z])
    gltf.write("sponza_lights.gltf")


def light_through_slot():
    """A 4 m room whose only light comes through a slot in its ceiling, 2 cm wide and 1 m long in a 2 cm slab, from a
    3.8 m panel (two triangles) facing down in a closed attic above. Each point of the room sees a thin strip of one
    large emitter, as lit Sponza's roof sees its skylight through a gap: light candidates drawn by the panel's
    unoccluded importance are almost all hidden, and ReSTIR's reuse copies the rare visible ones (the design notes)."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.7, 0.7, 0.7))
    floor = lambert(gltf, "floor", (0.5, 0.45, 0.4))
    slab = lambert(gltf, "slab", (0.6, 0.6, 0.6))
    light = emitter(gltf, "panel", (20.0, 19.0, 17.0))
    center = (0.0, 1.25, 0.0)
    room = [(corners, sub(center, centroid([corners])), floor if face == "-y" else walls)
            for face, corners, _ in box_faces((-2.0, 0.0, -2.0), (2.0, 2.5, 2.0), skip=("+y",))]
    add_quads(gltf, "room", room)
    # The ceiling: four slabs around the slot at |x| < 0.5, |z| < 0.01. Faces inside the slab, where two slabs meet,
    # are left out; the slot's long walls are the side slabs' faces, its ends the end slabs'.
    y0, y1, w = 2.5, 2.52, 0.01
    pieces = [((-2.0, y0, -2.0), (2.0, y1, -w), ()),
              ((-2.0, y0, w), (2.0, y1, 2.0), ()),
              ((-2.0, y0, -w), (-0.5, y1, w), ("-z", "+z")),
              ((0.5, y0, -w), (2.0, y1, w), ("-z", "+z"))]
    ceiling = [(corners, normal, slab)
               for lo, hi, skip in pieces for _, corners, normal in box_faces(lo, hi, skip=skip)]
    add_quads(gltf, "ceiling", ceiling)
    attic_center = (0.0, 2.76, 0.0)
    attic = [(corners, sub(attic_center, centroid([corners])), walls)
             for _, corners, _ in box_faces((-2.0, y1, -2.0), (2.0, 3.0, 2.0), skip=("-y",))]
    add_quads(gltf, "attic", attic)
    panel = [(-1.9, 2.99, -1.9), (1.9, 2.99, -1.9), (1.9, 2.99, 1.9), (-1.9, 2.99, 1.9)]
    add_quads(gltf, "panel", [(panel, (0, -1, 0), light)])
    # From a corner, looking down across the floor where the strips of light fall.
    look_at_camera(gltf, "slot camera", (-1.6, 1.8, -1.8), (0.3, 0.0, 0.6), 60.0)
    gltf.write("light_through_slot.gltf")


def thin_pole():
    """A dim room with a white backdrop near its far wall, lit by a ceiling strip just in front of it, out of the
    camera's view, and a dark pole 4 cm wide about 1.5 m in front of the backdrop. A camera moving sideways reveals the
    backdrop beside the pole every frame, where a denoiser's history fix must take the backdrop's light, never the
    pole's (design note M8, "The ghosting suite": a thin pole in front of a bright panel)."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.35, 0.35, 0.35))
    floor = lambert(gltf, "floor", (0.3, 0.28, 0.26))
    backdrop = lambert(gltf, "backdrop", (0.8, 0.8, 0.8))
    pole = lambert(gltf, "pole", (0.08, 0.08, 0.08))
    light = emitter(gltf, "light", (12.0, 12.0, 12.0))
    center = (0.0, 1.5, 0.0)
    room = [(corners, sub(center, centroid([corners])), floor if face == "-y" else walls)
            for face, corners, _ in box_faces((-3.0, 0.0, -3.0), (3.0, 3.0, 3.0))]
    add_quads(gltf, "room", room)
    add_quads(gltf, "backdrop", [([(-2.0, 0.0, 2.5), (2.0, 0.0, 2.5), (2.0, 2.6, 2.5), (-2.0, 2.6, 2.5)], (0, 0, -1),
                                  backdrop)])
    add_quads(gltf, "pole", [(corners, normal, pole)
                             for _, corners, normal in box_faces((-0.02, 0.0, 1.0), (0.02, 2.6, 1.04), skip=("-y",))])
    strip = [(-1.8, 2.98, 1.6), (1.8, 2.98, 1.6), (1.8, 2.98, 2.2), (-1.8, 2.98, 2.2)]
    add_quads(gltf, "light", [(strip, (0, -1, 0), light)])
    look_at_camera(gltf, "thin pole camera", (0.0, 1.3, -2.0), (0.0, 1.3, 2.5), 50.0)
    gltf.write("thin_pole.gltf")


def corner_room():
    """A dim corridor 1.5 m wide running toward +z, whose right wall ends at z = 0, where it opens into a room 5 m by 5 m
    on its right, lit by a ceiling panel. A camera walking down the corridor, looking ahead and to the right, sees more
    of the lit room past the corner every frame: whole regions with no history and, at first, no radiance cache entries
    (design note M8, "The ghosting suite": a corner into a lit room never seen)."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.6, 0.6, 0.6))
    floor = lambert(gltf, "floor", (0.45, 0.4, 0.35))
    accent = lambert(gltf, "accent", (0.7, 0.35, 0.2))
    light = emitter(gltf, "light", (15.0, 14.0, 12.0))
    h = 2.5
    add_quads(gltf, "corner room", [
        ([(-0.75, 0.0, -4.0), (6.0, 0.0, -4.0), (6.0, 0.0, 5.0), (-0.75, 0.0, 5.0)], (0, 1, 0), floor),
        ([(-0.75, h, -4.0), (-0.75, h, 5.0), (6.0, h, 5.0), (6.0, h, -4.0)], (0, -1, 0), walls),
        ([(-0.75, 0.0, -4.0), (-0.75, 0.0, 5.0), (-0.75, h, 5.0), (-0.75, h, -4.0)], (1, 0, 0), walls),
        ([(0.75, 0.0, -4.0), (0.75, h, -4.0), (0.75, h, 0.0), (0.75, 0.0, 0.0)], (-1, 0, 0), walls),
        ([(-0.75, 0.0, -4.0), (-0.75, h, -4.0), (0.75, h, -4.0), (0.75, 0.0, -4.0)], (0, 0, 1), walls),
        ([(0.75, 0.0, 0.0), (0.75, h, 0.0), (6.0, h, 0.0), (6.0, 0.0, 0.0)], (0, 0, 1), walls),
        ([(6.0, 0.0, 0.0), (6.0, h, 0.0), (6.0, h, 5.0), (6.0, 0.0, 5.0)], (-1, 0, 0), accent),
        ([(-0.75, 0.0, 5.0), (6.0, 0.0, 5.0), (6.0, h, 5.0), (-0.75, h, 5.0)], (0, 0, -1), walls),
    ])
    panel = [(3.0, h - 0.01, 1.5), (5.0, h - 0.01, 1.5), (5.0, h - 0.01, 3.5), (3.0, h - 0.01, 3.5)]
    add_quads(gltf, "light", [(panel, (0, -1, 0), light)])
    look_at_camera(gltf, "corner room camera", (0.0, 1.5, -3.5), (1.5, 1.5, -2.0), 60.0)
    gltf.write("corner_room.gltf")


def glossy_floor():
    """A hall 12 m long with a dark dielectric floor in two halves, near-mirror on the left (perceptual roughness 0.17:
    GGX alpha 0.029, under the renderer's near-mirror threshold of 0.05) and glossy on the right (0.25: alpha 0.0625),
    colored emissive panels along both walls and at the far end, and white boxes they light.
    A camera walking down the hall sees the reflections slide across the floor at the virtual image's depth, not the
    floor's: what specular reprojection by virtual motion exists for (the plan's "Walking over a glossy floor")."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.5, 0.5, 0.5))
    boxes = lambert(gltf, "boxes", (0.8, 0.8, 0.8))
    mirror_floor = furnace_material(gltf, "near-mirror floor", 0.05, 0.17, 0.0, specular=1.0, ior=1.5)
    glossy = furnace_material(gltf, "glossy floor", 0.05, 0.25, 0.0, specular=1.0, ior=1.5)
    warm = emitter(gltf, "warm panel", (12.0, 7.0, 3.0))
    cool = emitter(gltf, "cool panel", (3.0, 6.0, 12.0))
    white = emitter(gltf, "white panel", (8.0, 8.0, 8.0))
    center = (0.0, 2.0, 0.0)
    room = [(corners, sub(center, centroid([corners])), walls)
            for face, corners, _ in box_faces((-3.0, 0.0, -6.0), (3.0, 4.0, 6.0), skip=("-y",))]
    room.append(([(-3.0, 0.0, -6.0), (0.0, 0.0, -6.0), (0.0, 0.0, 6.0), (-3.0, 0.0, 6.0)], (0, 1, 0), mirror_floor))
    room.append(([(0.0, 0.0, -6.0), (3.0, 0.0, -6.0), (3.0, 0.0, 6.0), (0.0, 0.0, 6.0)], (0, 1, 0), glossy))
    add_quads(gltf, "hall", room)
    panels = []
    for k, z in enumerate((-4.0, -1.0, 2.0)):
        panels.append(([(-2.99, 1.2, z - 0.6), (-2.99, 1.2, z + 0.6), (-2.99, 2.6, z + 0.6), (-2.99, 2.6, z - 0.6)],
                       (1, 0, 0), warm if k % 2 == 0 else cool))
        panels.append(([(2.99, 1.2, z - 0.6), (2.99, 2.6, z - 0.6), (2.99, 2.6, z + 0.6), (2.99, 1.2, z + 0.6)],
                       (-1, 0, 0), cool if k % 2 == 0 else warm))
    panels.append(([(-1.5, 1.0, 5.99), (1.5, 1.0, 5.99), (1.5, 3.0, 5.99), (-1.5, 3.0, 5.99)], (0, 0, -1), white))
    add_quads(gltf, "panels", panels)
    for k, (x, z) in enumerate(((-1.6, -2.5), (1.4, 0.5), (-1.2, 3.5))):
        add_quads(gltf, f"box {k}", [(corners, normal, boxes) for _, corners, normal in
                                     box_faces((x - 0.35, 0.0, z - 0.35), (x + 0.35, 0.7, z + 0.35), skip=("-y",))])
    look_at_camera(gltf, "glossy floor camera", (0.0, 1.6, -5.0), (0.0, 0.6, 1.0), 60.0)
    gltf.write("glossy_floor.gltf")


def bump_normals(size, cell, strength, seed):
    """A tiling normal map (glTF's tangent space: +x right, +y up the image) of value noise: a random height per cell of
    `cell` texels, smoothstep-interpolated, its gradient scaled by `strength`."""
    state = seed

    def next_random():
        nonlocal state
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        return state / 0x7FFFFFFF

    cells = size // cell
    heights = [[next_random() for _ in range(cells)] for _ in range(cells)]

    def height(x, y):
        fx, fy = x / cell, y / cell
        ix, iy = int(math.floor(fx)), int(math.floor(fy))
        tx, ty = fx - ix, fy - iy
        sx, sy = tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty)

        def h(i, j):
            return heights[j % cells][i % cells]

        top = h(ix, iy) + (h(ix + 1, iy) - h(ix, iy)) * sx
        bottom = h(ix, iy + 1) + (h(ix + 1, iy + 1) - h(ix, iy + 1)) * sx
        return top + (bottom - top) * sy

    def pixel(x, y):
        dx = (height(x + 1, y) - height(x - 1, y)) * 0.5 * strength
        dy = (height(x, y - 1) - height(x, y + 1)) * 0.5 * strength  # up the image is -y
        n = normalize((-dx, -dy, 1.0))
        return tuple(int(round((c * 0.5 + 0.5) * 255.0)) for c in n)

    return png(size, size, 3, pixel)


def bumpy_wall():
    """A room whose far wall, a white Lambertian without a specular layer, carries a normal map of bumps a few texels
    wide. A panel just below the ceiling in front of the wall faces up, so the wall is lit only indirectly, by the
    ceiling above it at a grazing angle: noisy light, as on the pillar, whose shading is most of the wall's detail.
    Under the camera's 320 x 180 view a bump spans about 2.3 pixels: the denoiser's spatial filter blurs that shading
    unless it evaluates its neighbors' light with each pixel's own normal (decision 0091; the pillar in lit Sponza at
    the recorded camera lost it)."""
    gltf = Gltf()
    gltf.extensions.add("KHR_materials_specular")
    walls = lambert(gltf, "walls", (0.5, 0.5, 0.5))
    bumpy = gltf.material(
        "bumpy wall",
        pbrMetallicRoughness={"baseColorFactor": [0.8, 0.8, 0.8, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0},
        normalTexture={"index": gltf.texture(bump_normals(512, 4, 2.0, 91)), "scale": 1.0},
        extensions={"KHR_materials_specular": {"specularFactor": 0.0}})
    light = emitter(gltf, "light", (60.0, 56.0, 50.0))
    center = (0.0, 1.5, 0.0)
    room = [(corners, sub(center, centroid([corners])), walls)
            for face, corners, _ in box_faces((-2.0, 0.0, -2.0), (2.0, 3.0, 2.0), skip=("+z",))]
    add_quads(gltf, "room", room)
    add_quads(gltf, "bumpy wall", [([(-2.0, 0.0, 2.0), (2.0, 0.0, 2.0), (2.0, 3.0, 2.0), (-2.0, 3.0, 2.0)], (0, 0, -1),
                                    bumpy)])
    panel = [(-1.8, 2.9, 1.4), (1.8, 2.9, 1.4), (1.8, 2.9, 1.9), (-1.8, 2.9, 1.9)]
    add_quads(gltf, "light", [(panel, (0, 1, 0), light)])
    look_at_camera(gltf, "bumpy wall camera", (0.0, 1.5, -0.6), (0.0, 1.5, 2.0), 50.0)
    gltf.write("bumpy_wall.gltf")


def bumpy_floor():
    """A corridor whose gray Lambertian floor carries bumpy_wall's normal map 1.6 times as steep (slopes of 0.4, a
    carpet's), 10 m of it seen from 0.6 m up toward a ceiling panel at its far end: beyond about 2.5 m the view skims
    the floor and many bumps tilt past the eye, the ones that face the panel most, as on the Backrooms' far carpet. A
    mip's one mean normal shades that floor too bright (decision 0244)."""
    gltf = Gltf()
    gltf.extensions.add("KHR_materials_specular")
    walls = lambert(gltf, "walls", (0.5, 0.5, 0.5))
    bumpy = gltf.material(
        "bumpy floor",
        pbrMetallicRoughness={"baseColorFactor": [0.3, 0.3, 0.3, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0},
        normalTexture={"index": gltf.texture(bump_normals(512, 4, 2.0, 91)), "scale": 1.6},
        extensions={"KHR_materials_specular": {"specularFactor": 0.0}})
    light = emitter(gltf, "light", (30.0, 28.0, 25.0))
    center = (0.0, 1.3, 4.5)
    add_quads(gltf, "room", [(corners, sub(center, centroid([corners])), walls)
                             for face, corners, _ in box_faces((-1.5, 0.0, -1.0), (1.5, 2.6, 10.0), skip=("-y",))])
    floor = [(-1.5, 0.0, -1.0), (-1.5, 0.0, 10.0), (1.5, 0.0, 10.0), (1.5, 0.0, -1.0)]
    gltf.node("floor", mesh=gltf.mesh("floor", [gltf.primitive(
        floor, [(0.0, 1.0, 0.0)] * 4, [(0.0, 0.0), (0.0, 11.0), (3.0, 11.0), (3.0, 0.0)], [0, 1, 2, 0, 2, 3], bumpy)]))
    panel = [(-1.2, 2.59, 9.0), (1.2, 2.59, 9.0), (1.2, 2.59, 9.6), (-1.2, 2.59, 9.6)]
    add_quads(gltf, "light", [(panel, (0, -1, 0), light)])
    look_at_camera(gltf, "low camera", (0.0, 0.6, 0.0), (0.0, 0.3, 5.0), 50.0)
    gltf.write("bumpy_floor.gltf")


def glossy_bumps():
    """The bumpy wall's room with the far wall a glossy gold metal (perceptual roughness 0.3: GGX alpha 0.09, where the
    denoiser's specular history mostly follows virtual motion) under the same normal map, reflecting three colored
    strips on the wall behind the camera, with a dim panel on the ceiling for the rest of the room. No plane mirror's
    virtual image describes its reflections, as on Sponza's gold trim: virtual motion's history must fall back to
    surface motion here (decision 0092)."""
    gltf = Gltf()
    gltf.extensions.add("KHR_materials_specular")
    walls = lambert(gltf, "walls", (0.5, 0.5, 0.5))
    gold = gltf.material(
        "glossy bumps",
        pbrMetallicRoughness={"baseColorFactor": [1.0, 0.77, 0.34, 1.0], "metallicFactor": 1.0, "roughnessFactor": 0.3},
        normalTexture={"index": gltf.texture(bump_normals(512, 4, 2.0, 91)), "scale": 1.0})
    strips = [emitter(gltf, "red strip", (12.0, 2.0, 1.0)), emitter(gltf, "green strip", (2.0, 12.0, 2.0)),
              emitter(gltf, "blue strip", (1.0, 3.0, 12.0))]
    ceiling = emitter(gltf, "ceiling panel", (4.0, 4.0, 4.0))
    center = (0.0, 1.5, 0.0)
    room = [(corners, sub(center, centroid([corners])), walls)
            for face, corners, _ in box_faces((-2.0, 0.0, -2.0), (2.0, 3.0, 2.0), skip=("+z",))]
    add_quads(gltf, "room", room)
    add_quads(gltf, "glossy wall", [([(-2.0, 0.0, 2.0), (2.0, 0.0, 2.0), (2.0, 3.0, 2.0), (-2.0, 3.0, 2.0)], (0, 0, -1),
                                     gold)])
    add_quads(gltf, "strips", [([(x - 0.15, 0.4, -1.99), (x + 0.15, 0.4, -1.99), (x + 0.15, 2.6, -1.99),
                                 (x - 0.15, 2.6, -1.99)], (0, 0, 1), m)
                               for x, m in zip((-1.2, 0.0, 1.2), strips)])
    panel = [(-0.5, 2.99, -0.5), (0.5, 2.99, -0.5), (0.5, 2.99, 0.5), (-0.5, 2.99, 0.5)]
    add_quads(gltf, "ceiling light", [(panel, (0, -1, 0), ceiling)])
    look_at_camera(gltf, "glossy bumps camera", (0.0, 1.5, -0.6), (0.0, 1.5, 2.0), 50.0)
    gltf.write("glossy_bumps.gltf")


def mirror_room():
    """A 6 m room whose walls and floor carry a fine colored pattern (cells of 8 texels on a 256 texel tile, a tile per
    quad), lit by a ceiling panel. The far wall holds a 2.4 m planar mirror (a white conductor at roughness 0: GGX
    alpha at the floor, 0.002) and the left wall a 1.6 m one facing it, so the camera, looking diagonally at the far
    mirror, sees the room once and twice reflected. Static lighting, so a pan's motion heatmap through the mirrors is
    dark only if the motion vectors follow the reflections (primary surface replacement, M8 step 9; plan: Motion
    vectors, "computed through the mirror plane")."""
    gltf = Gltf()
    gltf.extensions.add("KHR_materials_specular")

    def pattern(x, y):
        cell = (x // 8) * 31 + (y // 8) * 17
        return (64 + (cell * 53) % 160, 64 + (cell * 97) % 160, 64 + (cell * 29) % 160)

    tile = gltf.texture(png(256, 256, 3, pattern))
    patterned = gltf.material(
        "patterned",
        pbrMetallicRoughness={"baseColorTexture": {"index": tile}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
        extensions={"KHR_materials_specular": {"specularFactor": 0.0}})
    mirror = conductor(gltf, "mirror", 0.0)
    light = emitter(gltf, "light", (20.0, 19.0, 17.0))
    center = (0.0, 1.5, 0.0)
    room = [(corners, sub(center, centroid([corners])), patterned)
            for face, corners, _ in box_faces((-3.0, 0.0, -3.0), (3.0, 3.0, 3.0))]
    add_quads(gltf, "room", room)
    add_quads(gltf, "mirrors", [
        ([(-1.2, 0.4, 2.99), (1.2, 0.4, 2.99), (1.2, 2.6, 2.99), (-1.2, 2.6, 2.99)], (0, 0, -1), mirror),
        ([(-2.99, 0.6, -0.8), (-2.99, 0.6, 0.8), (-2.99, 2.4, 0.8), (-2.99, 2.4, -0.8)], (1, 0, 0), mirror),
    ])
    panel = [(-0.8, 2.99, -0.8), (0.8, 2.99, -0.8), (0.8, 2.99, 0.8), (-0.8, 2.99, 0.8)]
    add_quads(gltf, "light", [(panel, (0, -1, 0), light)])
    look_at_camera(gltf, "mirror room camera", (1.8, 1.6, -2.2), (-0.3, 1.4, 3.0), 60.0)
    gltf.write("mirror_room.gltf")


def curved_mirror_room(back=False):
    """mirror_room's patterned room and ceiling panel with two mirror spheres in place of its planar mirrors: a large one
    (0.8 m) and a small one (0.3 m, curvature like Suzanne's cheeks), smooth vertex normals (1280 facets each), white
    conductors at roughness 0. A pan's motion heatmap through them is dark only if the replaced pixels' motion follows a
    curved mirror's virtual image, which sits closer than the path's length (the metal plan's stage 4). With `back`
    (curved_mirror_back.gltf) the spheres face inward and the mirror is double-sided, so the camera sees each from
    behind: convex there, though concave toward its normals."""
    gltf = Gltf()
    gltf.extensions.add("KHR_materials_specular")

    def pattern(x, y):
        cell = (x // 8) * 31 + (y // 8) * 17
        return (64 + (cell * 53) % 160, 64 + (cell * 97) % 160, 64 + (cell * 29) % 160)

    tile = gltf.texture(png(256, 256, 3, pattern))
    patterned = gltf.material(
        "patterned",
        pbrMetallicRoughness={"baseColorTexture": {"index": tile}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
        extensions={"KHR_materials_specular": {"specularFactor": 0.0}})
    mirror = conductor(gltf, "mirror", 0.0)
    if back:
        gltf.doc["materials"][mirror]["doubleSided"] = True
    light = emitter(gltf, "light", (20.0, 19.0, 17.0))
    center = (0.0, 1.5, 0.0)
    room = [(corners, sub(center, centroid([corners])), patterned)
            for face, corners, _ in box_faces((-3.0, 0.0, -3.0), (3.0, 3.0, 3.0))]
    add_quads(gltf, "room", room)
    for name, radius, position in (("large sphere", 0.8, [0.5, 1.3, 1.2]), ("small sphere", 0.3, [-1.0, 1.0, 0.4])):
        sphere = faceted_sphere(gltf, radius, 3, inward=back, smooth=True)
        gltf.node(name, mesh=gltf.mesh(name, [{**sphere, "material": mirror}]), translation=position)
    panel = [(-0.8, 2.99, -0.8), (0.8, 2.99, -0.8), (0.8, 2.99, 0.8), (-0.8, 2.99, 0.8)]
    add_quads(gltf, "light", [(panel, (0, -1, 0), light)])
    look_at_camera(gltf, "curved mirror room camera", (1.8, 1.6, -2.2), (0.0, 1.2, 1.0), 60.0)
    gltf.write("curved_mirror_back.gltf" if back else "curved_mirror_room.gltf")


def glass_room(light_only=False):
    """mirror_room's patterned room and ceiling panel with a smooth glass sphere (0.5 m, smooth-shaded, 1280 facets) and
    a smooth glass cube (0.6 m), IOR 1.5, closed solids: a pan's motion heatmap through them shows whether the replaced
    pixels' motion follows the scene refracted behind the glass (M10 step 2, stage 3 part 3), as the cube and sphere
    planned for the Backrooms will show it. With `light_only` (glass_room_light_only.gltf) the ceiling panel is
    light-only, as the Backrooms' troffer quads: its caustics through the glass come from manifold next event estimation
    alone (decision 0175)."""
    gltf = Gltf()
    gltf.extensions.update({"KHR_materials_specular", "KHR_materials_transmission", "KHR_materials_volume",
                            "KHR_materials_ior"})

    def pattern(x, y):
        cell = (x // 8) * 31 + (y // 8) * 17
        return (64 + (cell * 53) % 160, 64 + (cell * 97) % 160, 64 + (cell * 29) % 160)

    tile = gltf.texture(png(256, 256, 3, pattern))
    patterned = gltf.material(
        "patterned",
        pbrMetallicRoughness={"baseColorTexture": {"index": tile}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
        extensions={"KHR_materials_specular": {"specularFactor": 0.0}})

    def glass(name, thickness):
        return gltf.material(name, pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                         "metallicFactor": 0.0, "roughnessFactor": 0.0},
                             extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                         "KHR_materials_volume": {"thicknessFactor": thickness},
                                         "KHR_materials_ior": {"ior": 1.5}})

    light = emitter(gltf, "light", (20.0, 19.0, 17.0))
    if light_only:
        gltf.doc["materials"][light]["extras"] = {"lightOnly": True}
    center = (0.0, 1.5, 0.0)
    room = [(corners, sub(center, centroid([corners])), patterned)
            for face, corners, _ in box_faces((-3.0, 0.0, -3.0), (3.0, 3.0, 3.0))]
    add_quads(gltf, "room", room)
    sphere = faceted_sphere(gltf, 0.5, 3, smooth=True)
    gltf.node("glass sphere", mesh=gltf.mesh("glass sphere", [{**sphere, "material": glass("sphere glass", 1.0)}]),
              translation=[0.6, 1.2, 1.0])
    gltf.node("glass cube", mesh=box_mesh(gltf, "glass cube", (-1.5, 0.6, 0.3), (-0.9, 1.2, 0.9),
                                          glass("cube glass", 0.6)))
    panel = [(-0.8, 2.99, -0.8), (0.8, 2.99, -0.8), (0.8, 2.99, 0.8), (-0.8, 2.99, 0.8)]
    add_quads(gltf, "light", [(panel, (0, -1, 0), light)])
    look_at_camera(gltf, "glass room camera", (0.0, 1.4, -2.2), (-0.1, 1.0, 1.0), 60.0)
    gltf.write("glass_room_light_only.gltf" if light_only else "glass_room.gltf")


def glass_seams():
    """Primary surface replacement where decisions 0202 and 0203 fixed it by eye, one camera each, in glass_room's
    patterned room under its ceiling panel. A smooth glass slab (IOR 1.5, 1.2 x 0.9 x 0.1 m) stands sunk 5 mm into the
    floor, so the floor runs on inside it: the first camera looks low at the slab's foot, where a chain inside the glass
    meets the floor (0202: it ends there, as the reference sees it). A free-standing double-sided mirror (a white
    conductor at roughness 0) faces the slab across the room: the second camera sees its back (0202: replaced from
    either side), the third the slab in its front (0203: glass seen in a mirror replaced through)."""
    gltf = Gltf()
    gltf.extensions.update({"KHR_materials_specular", "KHR_materials_transmission", "KHR_materials_volume",
                            "KHR_materials_ior"})

    def pattern(x, y):
        cell = (x // 8) * 31 + (y // 8) * 17
        return (64 + (cell * 53) % 160, 64 + (cell * 97) % 160, 64 + (cell * 29) % 160)

    tile = gltf.texture(png(256, 256, 3, pattern))
    patterned = gltf.material(
        "patterned",
        pbrMetallicRoughness={"baseColorTexture": {"index": tile}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
        extensions={"KHR_materials_specular": {"specularFactor": 0.0}})
    glass = gltf.material("slab glass", pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                              "metallicFactor": 0.0, "roughnessFactor": 0.0},
                          extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                      "KHR_materials_volume": {"thicknessFactor": 0.1},
                                      "KHR_materials_ior": {"ior": 1.5}})
    mirror = gltf.material("two-sided mirror", pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                                     "metallicFactor": 1.0, "roughnessFactor": 0.0},
                           doubleSided=True)
    light = emitter(gltf, "light", (20.0, 19.0, 17.0))
    center = (0.0, 1.5, 0.0)
    room = [(corners, sub(center, centroid([corners])), patterned)
            for face, corners, _ in box_faces((-3.0, 0.0, -3.0), (3.0, 3.0, 3.0))]
    add_quads(gltf, "room", room)
    gltf.node("glass slab", mesh=box_mesh(gltf, "glass slab", (-0.6, -0.005, 1.0), (0.6, 0.9, 1.1), glass))
    # 1.6 m wide and 1.6 m tall in the plane z = -1.0, from x = -1.4 to 0.2; its front faces the slab (+z).
    add_quads(gltf, "mirror", [([(-1.4, 0.2, -1.0), (0.2, 0.2, -1.0), (0.2, 1.8, -1.0), (-1.4, 1.8, -1.0)],
                                (0, 0, 1), mirror)])
    panel = [(-0.8, 2.99, -0.8), (0.8, 2.99, -0.8), (0.8, 2.99, 0.8), (-0.8, 2.99, 0.8)]
    add_quads(gltf, "light", [(panel, (0, -1, 0), light)])
    look_at_camera(gltf, "slab foot camera", (0.3, 0.45, 0.2), (0.0, 0.0, 1.05), 50.0)
    look_at_camera(gltf, "mirror back camera", (-0.4, 1.1, -2.6), (-0.6, 1.0, -1.0), 60.0)
    # Aimed at the point where the slab's center, mirrored in the plane z = -1, shows: (-0.594, 0.777, -1.0).
    look_at_camera(gltf, "slab in mirror camera", (-1.0, 1.0, 0.4), (-0.594, 0.777, -1.0), 50.0)
    gltf.write("glass_seams.gltf")


def glowing_glass():
    """A smooth glass slab whose front face glows in a checker of 5 cm squares (an emission texture), upright in a closed
    lit room with the camera's end wall 2.5 m in front of it: the glow is on the face, and the reflection beside it in
    the glass layer 2.5 m behind it, so a strafing camera's history of the one can't stand for the other's."""
    gltf = Gltf()
    gltf.extensions.update({"KHR_materials_specular", "KHR_materials_transmission", "KHR_materials_volume",
                            "KHR_materials_ior", "KHR_materials_emissive_strength"})
    walls = lambert(gltf, "walls", (0.5, 0.5, 0.5))
    light = emitter(gltf, "light", (6.0, 6.0, 6.0))
    checker = gltf.texture(png(64, 64, 3, lambda x, y: (255, 255, 255) if (x // 32 + y // 32) % 2 else (0, 0, 0)))
    glass = gltf.material("glowing glass", pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                                 "metallicFactor": 0.0, "roughnessFactor": 0.0},
                          emissiveFactor=[1.0, 1.0, 1.0], emissiveTexture={"index": checker},
                          extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                      "KHR_materials_volume": {"thicknessFactor": 0.05},
                                      "KHR_materials_ior": {"ior": 1.5},
                                      "KHR_materials_emissive_strength": {"emissiveStrength": 100.0}})
    center = (0.0, 1.0, 0.0)
    add_quads(gltf, "room", [(corners, sub(center, centroid([corners])), walls)
                             for _, corners, _ in box_faces((-1.5, 0.0, -1.5), (1.5, 2.0, 1.5))])
    add_quads(gltf, "light", [([(-0.5, 1.99, -0.5), (0.5, 1.99, -0.5), (0.5, 1.99, 0.5), (-0.5, 1.99, 0.5)],
                               (0, -1, 0), light)])
    lo, hi = (-0.6, 0.6, 1.0), (0.6, 1.4, 1.05)
    primitives = []
    for name, corners, normal in box_faces(lo, hi):
        # Ten squares a meter on the front face; the other faces read one black texel.
        uvs = [(10.0 * x, 10.0 * y) if name == "-z" else (0.25, 0.25) for x, y, _ in corners]
        primitives.append(gltf.primitive(corners, [normal] * 4, uvs, [0, 1, 2, 0, 2, 3], glass))
    gltf.node("slab", mesh=gltf.mesh("slab", primitives))
    look_at_camera(gltf, "camera", (0.0, 1.0, -0.5), (0.0, 1.0, 1.0), 40.0)
    gltf.write("glowing_glass.gltf")


def mirror_copies():
    """One flat mirror mesh (1.6 x 1.6 m, a white conductor at roughness 0) placed twice in glass_seams' patterned room
    under its ceiling panel: on the far wall facing +z, then on the right wall facing -x. Copies of a mesh share its
    geometry index, so mirror next event estimation must tell them apart by instance too (passes.MirrorLight): the
    camera looks down at the floor in front of the second copy, which takes the panel's light through it."""
    gltf = Gltf()
    gltf.extensions.add("KHR_materials_specular")

    def pattern(x, y):
        cell = (x // 8) * 31 + (y // 8) * 17
        return (64 + (cell * 53) % 160, 64 + (cell * 97) % 160, 64 + (cell * 29) % 160)

    tile = gltf.texture(png(256, 256, 3, pattern))
    patterned = gltf.material(
        "patterned",
        pbrMetallicRoughness={"baseColorTexture": {"index": tile}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
        extensions={"KHR_materials_specular": {"specularFactor": 0.0}})
    mirror = conductor(gltf, "mirror", 0.0)
    light = emitter(gltf, "light", (20.0, 19.0, 17.0))
    center = (0.0, 1.5, 0.0)
    room = [(corners, sub(center, centroid([corners])), patterned)
            for face, corners, _ in box_faces((-3.0, 0.0, -3.0), (3.0, 3.0, 3.0))]
    add_quads(gltf, "room", room)
    # The mesh in its own frame: centered on the origin in the plane z = 0, facing +z, its foot 0.2 m off the floor.
    quad = gltf.mesh("mirror", [quad_primitive(gltf, [(-0.8, -0.8, 0.0), (0.8, -0.8, 0.0), (0.8, 0.8, 0.0),
                                                      (-0.8, 0.8, 0.0)], (0, 0, 1), mirror)])
    gltf.node("far mirror", mesh=quad, translation=[0.0, 1.0, -2.99])
    gltf.node("side mirror", mesh=quad, translation=[2.99, 1.0, 0.0],
              rotation=list(quat_axis_angle((0, 1, 0), -90.0)))  # +z turned to -x
    panel = [(-0.8, 2.99, -0.8), (0.8, 2.99, -0.8), (0.8, 2.99, 0.8), (-0.8, 2.99, 0.8)]
    add_quads(gltf, "light", [(panel, (0, -1, 0), light)])
    look_at_camera(gltf, "side mirror floor camera", (1.0, 2.0, 0.0), (2.4, 0.0, 0.0), 50.0)
    gltf.write("mirror_copies.gltf")


def mirror_pane():
    """glass_seams' patterned room and ceiling panel with a flat mirror (1.6 x 1.6 m, a white conductor at roughness 0)
    on the far wall and a tinted thin glass pane (IOR 1.5) standing floor to ceiling 0.49 m before it, so the panel's
    light reaches the floor before the pane through it twice: on its way to the mirror and back. Mirror next event
    estimation must pass the pane, dimmed, on both legs, as the indirect path's bounce does (passes.MirrorLight)."""
    gltf = Gltf()
    gltf.extensions.update({"KHR_materials_specular", "KHR_materials_transmission", "KHR_materials_ior"})

    def pattern(x, y):
        cell = (x // 8) * 31 + (y // 8) * 17
        return (64 + (cell * 53) % 160, 64 + (cell * 97) % 160, 64 + (cell * 29) % 160)

    tile = gltf.texture(png(256, 256, 3, pattern))
    patterned = gltf.material(
        "patterned",
        pbrMetallicRoughness={"baseColorTexture": {"index": tile}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
        extensions={"KHR_materials_specular": {"specularFactor": 0.0}})
    mirror = conductor(gltf, "mirror", 0.0)
    pane = gltf.material("tinted pane", pbrMetallicRoughness={"baseColorFactor": [0.95, 0.8, 0.6, 1.0],
                                                             "metallicFactor": 0.0, "roughnessFactor": 0.0},
                         extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                     "KHR_materials_ior": {"ior": 1.5}},
                         doubleSided=True)
    light = emitter(gltf, "light", (20.0, 19.0, 17.0))
    center = (0.0, 1.5, 0.0)
    room = [(corners, sub(center, centroid([corners])), patterned)
            for face, corners, _ in box_faces((-3.0, 0.0, -3.0), (3.0, 3.0, 3.0))]
    add_quads(gltf, "room", room)
    add_quads(gltf, "mirror", [([(-0.8, 0.2, -2.99), (0.8, 0.2, -2.99), (0.8, 1.8, -2.99), (-0.8, 1.8, -2.99)],
                                (0, 0, 1), mirror)])
    add_quads(gltf, "pane", [([(-1.2, 0.0, -2.5), (1.2, 0.0, -2.5), (1.2, 3.0, -2.5), (-1.2, 3.0, -2.5)], (0, 0, 1),
                              pane)])
    panel = [(-0.8, 2.99, -0.8), (0.8, 2.99, -0.8), (0.8, 2.99, 0.8), (-0.8, 2.99, 0.8)]
    add_quads(gltf, "light", [(panel, (0, -1, 0), light)])
    look_at_camera(gltf, "pane floor camera", (0.0, 2.0, -0.5), (0.0, 0.0, -1.8), 50.0)
    gltf.write("mirror_pane.gltf")


def mirrored_glass_fallback():
    """Glass seen in a mirror past glass seen first, where the chain falls back to the mirrored glass's face: the camera
    looks through a clear slab at a mirror on the far wall, which shows a glass box whose face toward the mirror is
    smooth and whose other faces are rough (roughness 0.5), so a chain that enters it can't leave and falls back to
    that face, shaded whole. Its reflection must not be the glass's leftover light too (passes.Indirect)."""
    gltf = Gltf()
    gltf.extensions.update({"KHR_materials_specular", "KHR_materials_transmission", "KHR_materials_volume",
                            "KHR_materials_ior"})

    def pattern(x, y):
        cell = (x // 8) * 31 + (y // 8) * 17
        return (64 + (cell * 53) % 160, 64 + (cell * 97) % 160, 64 + (cell * 29) % 160)

    tile = gltf.texture(png(256, 256, 3, pattern))
    patterned = gltf.material(
        "patterned",
        pbrMetallicRoughness={"baseColorTexture": {"index": tile}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
        extensions={"KHR_materials_specular": {"specularFactor": 0.0}})

    def glass(name, roughness):
        return gltf.material(name, pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0,
                                                         "roughnessFactor": roughness},
                             extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                         "KHR_materials_volume": {"thicknessFactor": 0.1},
                                         "KHR_materials_ior": {"ior": 1.5}})

    smooth = glass("smooth glass", 0.0)
    rough = glass("rough glass", 0.5)
    mirror = conductor(gltf, "mirror", 0.0)
    light = emitter(gltf, "light", (20.0, 19.0, 17.0))
    center = (0.0, 1.5, 0.0)
    room = [(corners, sub(center, centroid([corners])), patterned)
            for face, corners, _ in box_faces((-3.0, 0.0, -3.0), (3.0, 3.0, 3.0))]
    add_quads(gltf, "room", room)
    gltf.node("clear slab", mesh=box_mesh(gltf, "clear slab", (0.5, 0.3, 0.3), (0.55, 1.8, 2.0), smooth))
    box = [quad_primitive(gltf, corners, normal, smooth if face == "-x" else rough)
           for face, corners, normal in box_faces((-1.8, 0.6, -0.9), (-1.2, 1.6, -0.3))]
    gltf.node("glass box", mesh=gltf.mesh("glass box", box))
    add_quads(gltf, "mirror", [([(-2.99, 0.3, -0.8), (-2.99, 0.3, 0.8), (-2.99, 1.9, 0.8), (-2.99, 1.9, -0.8)],
                                (1, 0, 0), mirror)])
    panel = [(-0.8, 2.99, -0.8), (0.8, 2.99, -0.8), (0.8, 2.99, 0.8), (-0.8, 2.99, 0.8)]
    add_quads(gltf, "light", [(panel, (0, -1, 0), light)])
    look_at_camera(gltf, "slab to mirror camera", (1.5, 1.0, 1.5), (-2.99, 1.1, 0.0), 50.0)
    gltf.write("mirrored_glass_fallback.gltf")


def glass_on_emitter():
    """Absorption inside glass up to a surface that isn't glass: two smooth glass slabs (IOR 1.5, 0.3 x 0.11 x 0.3 m) sunk
    1 cm into an emissive floor that faces up, in an empty scene, seen straight down. The left slab is clear; the right
    absorbs to half over 0.1 m (KHR_materials_volume), the depth of glass above the floor, so its emitter shows at half
    the clear one's radiance: the segment from the top face to the floor runs inside the glass and ends on the floor."""
    gltf = Gltf()
    gltf.extensions.update({"KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_ior"})
    light = emitter(gltf, "floor light", (1.0, 1.0, 1.0))
    add_quads(gltf, "floor light", [([(-1.0, 0.0, -1.0), (-1.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 0.0, -1.0)], (0, 1, 0),
                                     light)])
    for name, x, volume in (("clear slab", -0.25, {"thicknessFactor": 0.1}),
                            ("absorbing slab", 0.25, {"thicknessFactor": 0.1, "attenuationColor": [0.5, 0.5, 0.5],
                                                      "attenuationDistance": 0.1})):
        glass = gltf.material(name, pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                          "metallicFactor": 0.0, "roughnessFactor": 0.0},
                              extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                          "KHR_materials_volume": volume,
                                          "KHR_materials_ior": {"ior": 1.5}})
        gltf.node(name, mesh=box_mesh(gltf, name, (x - 0.15, -0.01, -0.15), (x + 0.15, 0.1, 0.15), glass))
    look_at_camera(gltf, "straight down camera", (0.0, 1.2, 0.0), (0.0, 0.0, 0.0), 40.0, up=(0.0, 0.0, 1.0))
    gltf.write("glass_on_emitter.gltf")


def dispersive_mirror():
    """A lamp seen through dispersive glass, then a mirror: the camera looks along +z through a flat dispersive slab
    (IOR 1.5, Abbe number 20) at a flat mirror turned 45 degrees, which shows a lamp on its left facing it. Dispersion's
    bands leave the glass for the mirror and get no landing: the pixel keeps the lamp's light (passes.Dispersion)."""
    gltf = Gltf()
    gltf.extensions.update({"KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_ior",
                            "KHR_materials_dispersion"})
    walls = lambert(gltf, "walls", (0.4, 0.4, 0.4))
    glass = gltf.material("dispersive slab", pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                                   "metallicFactor": 0.0, "roughnessFactor": 0.0},
                          extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                      "KHR_materials_volume": {"thicknessFactor": 0.05},
                                      "KHR_materials_ior": {"ior": 1.5},
                                      "KHR_materials_dispersion": {"dispersion": 1.0}})
    mirror = conductor(gltf, "mirror", 0.0)
    light = emitter(gltf, "lamp", (5.0, 5.0, 5.0))
    center = (0.0, 1.5, 2.0)
    room = [(corners, sub(center, centroid([corners])), walls)
            for face, corners, _ in box_faces((-3.0, 0.0, -1.0), (3.0, 3.0, 5.0))]
    add_quads(gltf, "room", room)
    gltf.node("slab", mesh=box_mesh(gltf, "slab", (-0.8, 0.4, 0.5), (0.8, 1.6, 0.55), glass))
    add_quads(gltf, "mirror", [(oriented_quad((0.0, 1.0, 3.0), (-1.0, 0.0, -1.0), 0.8, 0.6), (-1.0, 0.0, -1.0),
                                mirror)])
    add_quads(gltf, "lamp", [(oriented_quad((-2.0, 1.0, 3.0), (1.0, 0.0, 0.0), 0.4, 0.3), (1.0, 0.0, 0.0), light)])
    look_at_camera(gltf, "slab mirror camera", (0.0, 1.0, -0.5), (0.0, 1.0, 3.0), 20.0)
    gltf.write("dispersive_mirror.gltf")


def glass_guide():
    """A light guide (decision 0207): glass_room's patterned room and ceiling panel with a smooth glass slab 3 m long,
    0.6 m tall and 3 cm thick (IOR 1.5), standing on supports' height 0.6 m off the floor along x. The camera, level
    with it, sees its end face 41 degrees off its normal: inside, the chain runs along the slab at 26 degrees,
    reflecting by total internal reflection about 48 times before the far end, as a Backrooms slab's narrow end seen
    along it does."""
    gltf = Gltf()
    gltf.extensions.update({"KHR_materials_specular", "KHR_materials_transmission", "KHR_materials_volume",
                            "KHR_materials_ior"})

    def pattern(x, y):
        cell = (x // 8) * 31 + (y // 8) * 17
        return (64 + (cell * 53) % 160, 64 + (cell * 97) % 160, 64 + (cell * 29) % 160)

    tile = gltf.texture(png(256, 256, 3, pattern))
    patterned = gltf.material(
        "patterned",
        pbrMetallicRoughness={"baseColorTexture": {"index": tile}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
        extensions={"KHR_materials_specular": {"specularFactor": 0.0}})
    glass = gltf.material("guide glass", pbrMetallicRoughness={"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                               "metallicFactor": 0.0, "roughnessFactor": 0.0},
                          extensions={"KHR_materials_transmission": {"transmissionFactor": 1.0},
                                      "KHR_materials_volume": {"thicknessFactor": 0.03},
                                      "KHR_materials_ior": {"ior": 1.5}})
    light = emitter(gltf, "light", (20.0, 19.0, 17.0))
    center = (0.0, 1.5, 0.0)
    room = [(corners, sub(center, centroid([corners])), patterned)
            for face, corners, _ in box_faces((-3.0, 0.0, -3.0), (3.0, 3.0, 3.0))]
    add_quads(gltf, "room", room)
    gltf.node("glass guide", mesh=box_mesh(gltf, "glass guide", (-1.5, 0.6, -0.015), (1.5, 1.2, 0.015), glass))
    panel = [(-0.8, 2.99, -0.8), (0.8, 2.99, -0.8), (0.8, 2.99, 0.8), (-0.8, 2.99, 0.8)]
    add_quads(gltf, "light", [(panel, (0, -1, 0), light)])
    look_at_camera(gltf, "guide end camera", (1.9, 0.9, 0.35), (1.5, 0.9, 0.0), 40.0)
    gltf.write("glass_guide.gltf")


def sheer_curtain():
    """glass_room's patterned room and ceiling panel with a sheer curtain across the view: a 1.7 x 2.3 m double-sided
    quad of stochastic opacity (alphaMode BLEND, alpha 0.5), a pale red diffuse fabric, under the ceiling panel with
    both its edges in view.
    Its pixels see the curtain or the room behind by a hashed choice that changes every frame (invariant 4), so it
    measures what M10 step 4's reactive mask is for: history across primary visibility that flips between layers."""
    gltf = Gltf()
    gltf.extensions.add("KHR_materials_specular")

    def pattern(x, y):
        cell = (x // 8) * 31 + (y // 8) * 17
        return (64 + (cell * 53) % 160, 64 + (cell * 97) % 160, 64 + (cell * 29) % 160)

    tile = gltf.texture(png(256, 256, 3, pattern))
    patterned = gltf.material(
        "patterned",
        pbrMetallicRoughness={"baseColorTexture": {"index": tile}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
        extensions={"KHR_materials_specular": {"specularFactor": 0.0}})
    curtain = gltf.material(
        "sheer curtain",
        pbrMetallicRoughness={"baseColorFactor": [0.9, 0.55, 0.45, 0.5], "metallicFactor": 0.0, "roughnessFactor": 1.0},
        extensions={"KHR_materials_specular": {"specularFactor": 0.0}},
        alphaMode="BLEND",
        doubleSided=True)
    light = emitter(gltf, "light", (20.0, 19.0, 17.0))
    center = (0.0, 1.5, 0.0)
    room = [(corners, sub(center, centroid([corners])), patterned)
            for face, corners, _ in box_faces((-3.0, 0.0, -3.0), (3.0, 3.0, 3.0))]
    add_quads(gltf, "room", room)
    add_quads(gltf, "curtain", [([(-1.0, 0.3, 0.0), (0.7, 0.3, 0.0), (0.7, 2.6, 0.0), (-1.0, 2.6, 0.0)],
                                 (0, 0, -1), curtain)])
    panel = [(-0.8, 2.99, -0.8), (0.8, 2.99, -0.8), (0.8, 2.99, 0.8), (-0.8, 2.99, 0.8)]
    add_quads(gltf, "light", [(panel, (0, -1, 0), light)])
    look_at_camera(gltf, "sheer curtain camera", (0.0, 1.4, -2.2), (-0.1, 1.0, 1.0), 60.0)
    gltf.write("sheer_curtain.gltf")


# --- The ghosting suite's animated scenes (M8 step 11) -------------------------------------------------------------


def lit_room(gltf, lo, hi, walls, floor, skip=()):
    """A box room's inward faces, the floor its own material."""
    center = tuple((a + b) / 2.0 for a, b in zip(lo, hi))
    return [(corners, sub(center, centroid([corners])), floor if face == "-y" else walls)
            for face, corners, _ in box_faces(lo, hi, skip=skip)]


def box_mesh(gltf, name, lo, hi, material):
    """An outward-facing box as one mesh."""
    return gltf.mesh(name, [quad_primitive(gltf, corners, normal, material)
                            for _, corners, normal in box_faces(lo, hi)])


def rotation_keys(axis, angles):
    """Quaternions for successive angles in degrees: keys at most 90 degrees apart, so LINEAR (slerp) follows them."""
    return [quat_axis_angle(axis, angle) for angle in angles]


def crossing_object():
    """A dark 0.6 m box crossing in front of a bright 3 m panel, 2.4 m in one second along x, then back: the panel's
    light revealed behind the box's trailing edge every frame (the plan's "object crossing an emissive background")."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.5, 0.5, 0.5))
    dark = lambert(gltf, "dark box", (0.1, 0.1, 0.1))
    panel = emitter(gltf, "panel", (8.0, 8.0, 8.0))
    add_quads(gltf, "room", lit_room(gltf, (-3.0, 0.0, -3.0), (3.0, 3.0, 3.0), walls, walls))
    add_quads(gltf, "panel", [([(-1.5, 0.3, 2.99), (1.5, 0.3, 2.99), (1.5, 2.7, 2.99), (-1.5, 2.7, 2.99)], (0, 0, -1),
                                panel)])
    box = gltf.node("crosser", mesh=box_mesh(gltf, "crosser", (-0.3, -0.3, -0.3), (0.3, 0.3, 0.3), dark),
                    translation=[-1.2, 1.5, 1.5])
    times = gltf.accessor([0.0, 1.0, 2.0], "SCALAR", bounds=True)
    gltf._add("animations", {"name": "cross", "samplers": [
        {"input": times, "output": gltf.accessor([(-1.2, 1.5, 1.5), (1.2, 1.5, 1.5), (-1.2, 1.5, 1.5)], "VEC3"),
         "interpolation": "LINEAR"}],
        "channels": [{"sampler": 0, "target": {"node": box, "path": "translation"}}]})
    look_at_camera(gltf, "crossing camera", (0.0, 1.5, -2.0), (0.0, 1.5, 3.0), 60.0)
    gltf.write("crossing_object.gltf")


def door_rooms():
    """Two rooms joined by a 1 m doorway: the camera's, dark but for what comes through, and a lit one beyond with a
    ceiling panel. A door hinged at the doorway's edge opens 100 degrees over 1.5 s: a lit room never seen, revealed
    behind a moving occluder (the plan's "a door between a lit and a dark room")."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.6, 0.6, 0.6))
    floor = lambert(gltf, "floor", (0.45, 0.4, 0.35))
    door = lambert(gltf, "door", (0.55, 0.35, 0.2))
    light = emitter(gltf, "light", (30.0, 28.0, 24.0))
    quads = lit_room(gltf, (-2.0, 0.0, -3.0), (2.0, 2.5, 3.0), walls, floor)
    # The partition at z = 0, 10 cm thick, with a 1 m by 2 m doorway from x = -0.5 to 0.5.
    for z, facing in ((-0.05, (0, 0, -1)), (0.05, (0, 0, 1))):
        quads += [([(-2.0, 0.0, z), (-0.5, 0.0, z), (-0.5, 2.5, z), (-2.0, 2.5, z)], facing, walls),
                  ([(0.5, 0.0, z), (2.0, 0.0, z), (2.0, 2.5, z), (0.5, 2.5, z)], facing, walls),
                  ([(-0.5, 2.0, z), (0.5, 2.0, z), (0.5, 2.5, z), (-0.5, 2.5, z)], facing, walls)]
    quads += [([(-0.5, 0.0, -0.05), (-0.5, 0.0, 0.05), (-0.5, 2.0, 0.05), (-0.5, 2.0, -0.05)], (1, 0, 0), walls),
              ([(0.5, 0.0, -0.05), (0.5, 2.0, -0.05), (0.5, 2.0, 0.05), (0.5, 0.0, 0.05)], (-1, 0, 0), walls),
              ([(-0.5, 2.0, -0.05), (0.5, 2.0, -0.05), (0.5, 2.0, 0.05), (-0.5, 2.0, 0.05)], (0, -1, 0), walls)]
    add_quads(gltf, "rooms", quads)
    add_quads(gltf, "light", [([(-0.6, 2.499, 1.2), (0.6, 2.499, 1.2), (0.6, 2.499, 2.4), (-0.6, 2.499, 2.4)],
                                (0, -1, 0), light)])
    # The door, 0.98 x 1.98 x 0.04 m, hinged on the doorway's left edge (x = -0.5), opening toward the lit room.
    leaf = gltf.node("door leaf", root=False,
                     mesh=box_mesh(gltf, "door", (0.01, 0.01, -0.02), (0.99, 1.99, 0.02), door))
    hinge = gltf.node("hinge", children=[leaf], translation=[-0.5, 0.0, 0.0])
    times = gltf.accessor([0.0, 0.75, 1.5], "SCALAR", bounds=True)
    gltf._add("animations", {"name": "open", "samplers": [
        {"input": times, "output": gltf.accessor(rotation_keys((0, 1, 0), [0.0, -50.0, -100.0]), "VEC4"),
         "interpolation": "LINEAR"}],
        "channels": [{"sampler": 0, "target": {"node": hinge, "path": "rotation"}}]})
    look_at_camera(gltf, "door camera", (0.6, 1.5, -2.6), (0.0, 1.1, 1.5), 60.0)
    gltf.write("door_rooms.gltf")


def spinning_fan():
    """Four 0.6 m dark blades on a hub turning a full turn a second in front of a bright 2 m panel, 1 m behind them:
    thin occluders sweeping across a light, revealing it behind every blade each frame (the plan's spinning fan)."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.5, 0.5, 0.5))
    blade = lambert(gltf, "blades", (0.15, 0.15, 0.15))
    panel = emitter(gltf, "panel", (10.0, 10.0, 10.0))
    add_quads(gltf, "room", lit_room(gltf, (-3.0, 0.0, -3.0), (3.0, 3.0, 3.0), walls, walls))
    add_quads(gltf, "panel", [([(-1.0, 0.5, 2.99), (1.0, 0.5, 2.99), (1.0, 2.5, 2.99), (-1.0, 2.5, 2.99)], (0, 0, -1),
                                panel)])
    blades = []
    for k in range(4):
        blades.append(gltf.node(f"blade {k}", root=False,
                                mesh=box_mesh(gltf, f"blade {k}", (0.05, -0.06, -0.01), (0.65, 0.06, 0.01), blade),
                                rotation=list(quat_axis_angle((0, 0, 1), 90.0 * k))))
    hub = gltf.node("hub", children=blades, translation=[0.0, 1.5, 2.0])
    times = gltf.accessor([0.0, 0.25, 0.5, 0.75, 1.0], "SCALAR", bounds=True)
    gltf._add("animations", {"name": "spin", "samplers": [
        {"input": times, "output": gltf.accessor(rotation_keys((0, 0, 1), [0.0, 90.0, 180.0, 270.0, 360.0]), "VEC4"),
         "interpolation": "LINEAR"}],
        "channels": [{"sampler": 0, "target": {"node": hub, "path": "rotation"}}]})
    look_at_camera(gltf, "fan camera", (0.4, 1.5, -1.5), (0.0, 1.5, 3.0), 60.0)
    gltf.write("spinning_fan.gltf")


def swinging_lamp():
    """A 20 cm emissive lamp on a 1.2 m cord swinging 30 degrees either way about a ceiling pivot, two seconds a swing,
    the room's only light: its light and the shadows it casts sweep over the walls and the floor (the plan's "a lamp
    swinging on a cord"), with a pillar to cast them."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.6, 0.6, 0.6))
    floor = lambert(gltf, "floor", (0.5, 0.45, 0.4))
    cord = lambert(gltf, "cord", (0.1, 0.1, 0.1))
    glow = emitter(gltf, "lamp", (60.0, 50.0, 35.0))
    add_quads(gltf, "room", lit_room(gltf, (-3.0, 0.0, -3.0), (3.0, 3.0, 3.0), walls, floor))
    add_quads(gltf, "pillar", [(corners, normal, walls) for _, corners, normal in
                               box_faces((0.8, 0.0, 0.6), (1.2, 3.0, 1.0), skip=("-y", "+y"))])
    cord_node = gltf.node("cord", root=False, mesh=box_mesh(gltf, "cord", (-0.01, -1.2, -0.01), (0.01, 0.0, 0.01), cord))
    lamp_node = gltf.node("lamp", root=False, mesh=box_mesh(gltf, "lamp", (-0.1, -1.4, -0.1), (0.1, -1.2, 0.1), glow))
    pivot = gltf.node("pivot", children=[cord_node, lamp_node], translation=[0.0, 3.0, 0.5])
    times = gltf.accessor([0.0, 0.5, 1.0, 1.5, 2.0], "SCALAR", bounds=True)
    gltf._add("animations", {"name": "swing", "samplers": [
        {"input": times, "output": gltf.accessor(rotation_keys((0, 0, 1), [0.0, 30.0, 0.0, -30.0, 0.0]), "VEC4"),
         "interpolation": "LINEAR"}],
        "channels": [{"sampler": 0, "target": {"node": pivot, "path": "rotation"}}]})
    look_at_camera(gltf, "lamp camera", (-1.5, 1.6, -2.4), (0.3, 1.2, 1.2), 70.0)
    gltf.write("swinging_lamp.gltf")


def waving_figure():
    """A 1.7 m figure skinned to three joints, its torso (0.5 x 0.9 x 0.25 m on legs) on the root and an arm on each
    shoulder, waving both arms 70 degrees up and down twice a second in front of a bright 3 m panel: skinned motion
    against a light it reveals and covers (the plan's "a character waving its arms"; skinned as skinned_bar, so its
    vertices move by joint weights each frame)."""
    gltf = Gltf()
    walls = lambert(gltf, "walls", (0.5, 0.5, 0.5))
    body = lambert(gltf, "figure", (0.35, 0.3, 0.3))
    panel = emitter(gltf, "panel", (8.0, 8.0, 8.0))
    add_quads(gltf, "room", lit_room(gltf, (-3.0, 0.0, -3.0), (3.0, 3.0, 3.0), walls, walls))
    add_quads(gltf, "panel", [([(-1.5, 0.2, 2.99), (1.5, 0.2, 2.99), (1.5, 2.8, 2.99), (-1.5, 2.8, 2.99)], (0, 0, -1),
                                panel)])
    # Boxes in bind pose, each rigidly weighted to one joint: 0 the root (legs, torso, head), 1 the left shoulder at
    # (-0.3, 1.45, 1.5), 2 the right at (0.3, 1.45, 1.5). The arms hang along -y from their shoulders.
    parts = [((-0.2, 0.0, 1.42), (-0.05, 0.75, 1.58), 0), ((0.05, 0.0, 1.42), (0.2, 0.75, 1.58), 0),
             ((-0.25, 0.75, 1.375), (0.25, 1.5, 1.625), 0), ((-0.11, 1.5, 1.39), (0.11, 1.72, 1.61), 0),
             ((-0.4, 0.75, 1.44), (-0.28, 1.45, 1.56), 1), ((0.28, 0.75, 1.44), (0.4, 1.45, 1.56), 2)]
    positions, normals, uvs, indices, joints, weights = [], [], [], [], [], []
    for lo, hi, joint in parts:
        for _, corners, normal in box_faces(lo, hi):
            n = normalize(cross(sub(corners[1], corners[0]), sub(corners[2], corners[0])))
            quad = corners if dot(n, normal) > 0 else [corners[0], corners[3], corners[2], corners[1]]
            base = len(positions)
            for corner, uv in zip(quad, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
                positions.append(corner)
                normals.append(tuple(float(c) for c in normal))
                uvs.append(uv)
                joints.append((joint, 0, 0, 0))
                weights.append((1.0, 0.0, 0.0, 0.0))
            indices += [base, base + 1, base + 2, base, base + 2, base + 3]
    mesh = gltf.mesh("figure", [gltf.primitive(positions, normals, uvs, indices, body, joints, weights)])
    left = gltf.node("left shoulder", root=False, translation=[-0.3, 1.45, 0.0])
    right = gltf.node("right shoulder", root=False, translation=[0.3, 1.45, 0.0])
    root = gltf.node("figure root", children=[left, right], translation=[0.0, 0.0, 1.5])

    def inverse_translation(x, y, z):
        return (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -x, -y, -z, 1.0)

    skin = gltf._add("skins", {
        "name": "figure skin",
        "joints": [root, left, right],
        "skeleton": root,
        "inverseBindMatrices": gltf.accessor([inverse_translation(0.0, 0.0, 1.5), inverse_translation(-0.3, 1.45, 1.5),
                                              inverse_translation(0.3, 1.45, 1.5)], "MAT4"),
    })
    gltf.node("figure", mesh=mesh, skin=skin)
    times = gltf.accessor([0.0, 0.25, 0.5], "SCALAR", bounds=True)
    gltf._add("animations", {"name": "wave", "samplers": [
        {"input": times, "output": gltf.accessor(rotation_keys((0, 0, 1), [0.0, -70.0, 0.0]), "VEC4"),
         "interpolation": "LINEAR"},
        {"input": times, "output": gltf.accessor(rotation_keys((0, 0, 1), [0.0, 70.0, 0.0]), "VEC4"),
         "interpolation": "LINEAR"}],
        "channels": [{"sampler": 0, "target": {"node": left, "path": "rotation"}},
                     {"sampler": 1, "target": {"node": right, "path": "rotation"}}]})
    look_at_camera(gltf, "figure camera", (0.5, 1.3, -1.5), (0.0, 1.2, 1.5), 60.0)
    gltf.write("waving_figure.gltf")


def calabi_yau(alone=False):
    """A Calabi-Yau cross-section of brushed metal turning in four dimensions (passes.CalabiYau): Hanson's surface
    z1^5 + z2^5 = 1, 25 patches of a grid each, its brush along each patch's u, in a gray room under a soft ceiling
    panel with a warm and a cool panel on the side walls. A vertex's position holds Re z1, Re z2 and Im z1, and its
    weights to the first two joints Im z2; those joints' turns are the two quaternions of the 4D rotation, which come
    back to the start after 80 seconds. Self-intersecting, so double-sided. With `alone` (calabi_yau_surface) there is
    only the surface, about the origin at its own size, for the cooker to attach to a node of another scene."""
    power, cells, reach, fourth = 5, 36, 1.2, 2.0
    gltf = Gltf()
    if not alone:
        walls = lambert(gltf, "walls", (0.45, 0.45, 0.45))
        floor = lambert(gltf, "floor", (0.25, 0.25, 0.25))
    gltf.extensions.add("KHR_materials_anisotropy")
    metal = gltf.material("brushed metal", doubleSided=True,
                          pbrMetallicRoughness={"baseColorFactor": [0.86, 0.87, 0.92, 1.0], "metallicFactor": 1.0,
                                                "roughnessFactor": 0.3},
                          extensions={"KHR_materials_anisotropy": {"anisotropyStrength": 0.8, "anisotropyRotation": 0.0}})
    if not alone:
        add_quads(gltf, "room", lit_room(gltf, (-3.0, 0.0, -3.5), (3.0, 3.6, 3.0), walls, floor))
        for name, radiance, corners, facing in (
                ("ceiling panel", (7.0, 7.0, 7.0), [(-1.0, 3.59, -1.5), (1.0, 3.59, -1.5), (1.0, 3.59, 0.5), (-1.0, 3.59, 0.5)],
                 (0, -1, 0)),
                ("warm panel", (12.0, 6.0, 2.5), [(-2.99, 0.6, -1.6), (-2.99, 3.0, -1.6), (-2.99, 3.0, -0.8), (-2.99, 0.6, -0.8)],
                 (1, 0, 0)),
                ("cool panel", (2.5, 5.0, 12.0), [(2.99, 0.6, -1.6), (2.99, 3.0, -1.6), (2.99, 3.0, -0.8), (2.99, 0.6, -0.8)],
                 (-1, 0, 0))):
            add_quads(gltf, name, [(corners, facing, emitter(gltf, name, radiance))])

    def surface(u, v, k1, k2):
        # Steps in u shrink toward the patch's edges, where the surface's powers bend most.
        w = complex(0.25 * math.pi * (1.0 - math.cos(math.pi * u)), reach * (2.0 * v - 1.0))
        z1 = cmath.exp(2j * math.pi * k1 / power) * cmath.cos(w) ** (2.0 / power)
        z2 = cmath.exp(2j * math.pi * k2 / power) * cmath.sin(w) ** (2.0 / power)
        return z1.real, z2.real, z1.imag, z2.imag

    positions, normals, uvs, indices, joints, weights = [], [], [], [], [], []
    step = 0.5 / cells
    for patch in range(power * power):
        k1, k2 = divmod(patch, power)
        first = len(positions)
        for j in range(cells + 1):
            for i in range(cells + 1):
                u, v = i / cells, j / cells
                point = surface(u, v, k1, k2)
                along_u = sub(surface(min(u + step, 1.0), v, k1, k2)[:3], surface(max(u - step, 0.0), v, k1, k2)[:3])
                along_v = sub(surface(u, min(v + step, 1.0), k1, k2)[:3], surface(u, max(v - step, 0.0), k1, k2)[:3])
                positions.append(point[:3])
                normals.append(normalize(cross(along_u, along_v)))
                uvs.append(((k1 + u) / power, (k2 + v) / power))
                joints.append((0, 1, 0, 0))
                weights.append((0.5 + 0.5 * point[3] / fourth, 0.5 - 0.5 * point[3] / fourth, 0.0, 0.0))
        for j in range(cells):
            for i in range(cells):
                a = first + j * (cells + 1) + i
                b = a + cells + 1
                indices += [a, a + 1, b + 1, a, b + 1, b]
    mesh = gltf.mesh("calabi-yau", [gltf.primitive(positions, normals, uvs, indices, metal, joints, weights)])
    left = gltf.node("left turn", root=False)
    right = gltf.node("right turn", root=False)
    root = gltf.node("calabi-yau root", children=[left, right], translation=[0.0, 0.0 if alone else 1.7, 0.0],
                     scale=[1.0 if alone else 0.75] * 3)
    skin = gltf._add("skins", {"name": "calabi-yau", "joints": [left, right, root], "skeleton": root})
    gltf.node("calabi-yau", mesh=mesh, skin=skin)
    seconds, keys = 80.0, 9
    times = gltf.accessor([seconds * k / (keys - 1) for k in range(keys)], "SCALAR", bounds=True)
    gltf._add("animations", {"name": "turn", "samplers": [
        {"input": times, "output": gltf.accessor(rotation_keys(axis, [360.0 * turns * k / (keys - 1) for k in range(keys)]),
                                                 "VEC4"), "interpolation": "LINEAR"}
        for axis, turns in ((normalize((1.0, 2.0, 0.6)), 2), (normalize((-0.5, 1.0, 1.4)), 1))],
        "channels": [{"sampler": 0, "target": {"node": left, "path": "rotation"}},
                     {"sampler": 1, "target": {"node": right, "path": "rotation"}}]})
    if not alone:
        look_at_camera(gltf, "calabi-yau camera", (0.0, 1.8, -3.3), (0.0, 1.65, 0.0), 52.0)
    gltf.write("calabi_yau_surface.gltf" if alone else "calabi_yau.gltf")


def light_only_scene(light_only):
    """An 8 m floor under a 4 m quad facing down 1 m above it, and a 1 m by 60 cm panel standing at the floor's far
    end facing back, below the quad as the fixture camera sees them (decision 0100). In light_only.gltf the quad is light-only (sampled, never hit) and the panel display-only
    (seen, never sampled, lighting nothing). In light_only_twin.gltf the quad is an ordinary emitter and the panel is
    black and emits nothing, so the two floors receive the same light and must match. The quad is large and near, so a
    BSDF ray finds it often: light samples on it take MIS weights near 2/3 in the twin, and a light-only emitter's
    samples weighed the same way would leave its floor about a quarter dark. The floor camera looks down from under the
    quad with its frame's top edge below the horizon, so it sees neither the quad nor the panel (behind it); the
    fixture camera looks along the floor at both."""
    gltf = Gltf()
    floor = lambert(gltf, "floor", (0.5, 0.5, 0.5))
    add_quads(gltf, "floor", [([(-4.0, 0.0, -4.0), (4.0, 0.0, -4.0), (4.0, 0.0, 4.0), (-4.0, 0.0, 4.0)], (0, 1, 0),
                               floor)])
    light = emitter(gltf, "light-only quad" if light_only else "quad", (2.0, 2.0, 2.0))
    if light_only:
        gltf.doc["materials"][light]["extras"] = {"lightOnly": True}
    add_quads(gltf, "quad", [([(-2.0, 1.0, -2.0), (2.0, 1.0, -2.0), (2.0, 1.0, 2.0), (-2.0, 1.0, 2.0)], (0, -1, 0),
                              light)])
    if light_only:
        panel = emitter(gltf, "display-only panel", (5.0, 3.0, 1.0))
        gltf.doc["materials"][panel]["extras"] = {"displayOnly": True}
    else:
        panel = lambert(gltf, "black panel", (0.0, 0.0, 0.0))
    add_quads(gltf, "panel", [([(-0.5, 0.1, -3.0), (0.5, 0.1, -3.0), (0.5, 0.7, -3.0), (-0.5, 0.7, -3.0)], (0, 0, 1),
                               panel)])
    look_at_camera(gltf, "floor camera", (0.0, 0.5, -1.5), (0.0, 0.0, -0.5), 50.0)
    look_at_camera(gltf, "fixture camera", (0.0, 0.3, 3.0), (0.0, 0.6, -1.0), 60.0)
    gltf.write("light_only.gltf" if light_only else "light_only_twin.gltf")


def light_only_glossy():
    """light_only's 8 m floor under its light-only 4 m quad 1 m up, with two conductor walls 90 cm tall standing on the
    floor: one across the back (roughness 0.2: GGX alpha 0.04) and one along the left (roughness 0.4: alpha 0.16). The
    floor's bounce rays meet the walls, glossy vertices whose light is the light-only quad's alone: light samples at
    MIS weight 1 took the GGX peak whole there, and decision 0126 has the vertex's BSDF ray find the quad too. The
    camera sees the floor and both walls, never the quad (no ray hits it)."""
    gltf = Gltf()
    floor = lambert(gltf, "floor", (0.5, 0.5, 0.5))
    add_quads(gltf, "floor", [([(-4.0, 0.0, -4.0), (4.0, 0.0, -4.0), (4.0, 0.0, 4.0), (-4.0, 0.0, 4.0)], (0, 1, 0),
                               floor)])
    light = emitter(gltf, "light-only quad", (2.0, 2.0, 2.0))
    gltf.doc["materials"][light]["extras"] = {"lightOnly": True}
    add_quads(gltf, "quad", [([(-2.0, 1.0, -2.0), (2.0, 1.0, -2.0), (2.0, 1.0, 2.0), (-2.0, 1.0, 2.0)], (0, -1, 0),
                              light)])
    smooth = conductor(gltf, "smooth wall", 0.2)
    rough = conductor(gltf, "glossy wall", 0.4)
    add_quads(gltf, "back wall", [([(-1.5, 0.0, -1.5), (1.5, 0.0, -1.5), (1.5, 0.9, -1.5), (-1.5, 0.9, -1.5)],
                                   (0, 0, 1), smooth)])
    add_quads(gltf, "left wall", [([(-1.5, 0.0, 1.5), (-1.5, 0.0, -1.5), (-1.5, 0.9, -1.5), (-1.5, 0.9, 1.5)],
                                   (1, 0, 0), rough)])
    look_at_camera(gltf, "floor camera", (0.6, 0.6, 1.6), (-0.4, 0.2, -1.0), 60.0)
    gltf.write("light_only_glossy.gltf")


def receive_only_scene(panel_kind, floor_albedo, filename):
    """A troffer lens's situation (decision 0127): a white panel 80 cm tall standing on the plane x = 0, facing +x, lit
    point-blank by a light-only quad 5 cm above its top edge, facing down. Two mirror strips lie in the floor 1.8 to
    2.6 m out, a smooth one (a delta) at -z and a near-mirror one (roughness 0.15, GGX alpha 0.0225) at +z. The panel
    is `panel_kind`: "receive" (receive-only: reflects toward the camera only), "black" (ordinary, reflecting nothing),
    or "ordinary" (white). The floor's albedo is `floor_albedo` (0 for black).

    The panel can't see itself in the strips (its image lies in its own plane), and with a black floor nothing but the
    quad lights it, so receive_only_dark and receive_only_dark_twin (receive-only and ordinary panels, black floors)
    must match everywhere: the panel seen directly and in both strips. receive_only and receive_only_black (receive-only
    and black panels, gray floors) must match on the floor, which an ordinary white panel would light. The mirror camera
    (the first) looks at the panel past the strips, which show it; the floor camera (the second) looks down at the floor
    between the panel and the strips, seeing neither."""
    gltf = Gltf()
    floor = lambert(gltf, "floor", (floor_albedo, floor_albedo, floor_albedo))
    floor_quads = [((-4.0, -4.0), (1.8, 4.0)), ((2.6, -4.0), (4.0, 4.0)), ((1.8, -4.0), (2.6, -0.6)),
                   ((1.8, 0.6), (2.6, 4.0))]
    add_quads(gltf, "floor", [([(x0, 0.0, z0), (x1, 0.0, z0), (x1, 0.0, z1), (x0, 0.0, z1)], (0, 1, 0), floor)
                              for (x0, z0), (x1, z1) in floor_quads])
    smooth = conductor(gltf, "smooth strip", 0.0)
    near_mirror = conductor(gltf, "near-mirror strip", 0.15)
    add_quads(gltf, "strips", [([(1.8, 0.0, -0.6), (2.6, 0.0, -0.6), (2.6, 0.0, 0.0), (1.8, 0.0, 0.0)], (0, 1, 0), smooth),
                               ([(1.8, 0.0, 0.0), (2.6, 0.0, 0.0), (2.6, 0.0, 0.6), (1.8, 0.0, 0.6)], (0, 1, 0),
                                near_mirror)])
    light = emitter(gltf, "light-only quad", (4.0, 4.0, 4.0))
    gltf.doc["materials"][light]["extras"] = {"lightOnly": True}
    add_quads(gltf, "quad", [([(0.02, 1.15, -0.3), (0.62, 1.15, -0.3), (0.62, 1.15, 0.3), (0.02, 1.15, 0.3)],
                              (0, -1, 0), light)])
    albedo = 0.0 if panel_kind == "black" else 0.9
    panel = lambert(gltf, f"{panel_kind} panel", (albedo, albedo, albedo))
    if panel_kind == "receive":
        gltf.doc["materials"][panel]["extras"] = {"receiveOnly": True}
    add_quads(gltf, "panel", [([(0.0, 0.3, -0.5), (0.0, 0.3, 0.5), (0.0, 1.1, 0.5), (0.0, 1.1, -0.5)], (1, 0, 0),
                               panel)])
    look_at_camera(gltf, "mirror camera", (3.4, 0.5, 0.0), (0.0, 0.4, 0.0), 50.0)
    look_at_camera(gltf, "floor camera", (0.45, 0.7, 0.6), (0.45, 0.0, 0.2), 40.0)
    gltf.write(filename)


def cycles_calibration():
    """tools/blender/calibrate_cycles.py's scene, as the Backrooms export converts it (the design notes):
    a Cycles area light of P = 10 W, square, 0.59 m, facing down 2 m above an 8 m floor of albedo 0.8, becomes a
    light-only quad of radiance P / (pi A) in stored units (Blender's scene-linear 1.0 is the engine's 1.0). A camera
    1 m up looks straight down with a 5 degree field, at the floor directly below the light's center."""
    gltf = Gltf()
    floor = lambert(gltf, "floor", (0.8, 0.8, 0.8))
    add_quads(gltf, "floor", [([(-4.0, 0.0, -4.0), (4.0, 0.0, -4.0), (4.0, 0.0, 4.0), (-4.0, 0.0, 4.0)], (0, 1, 0),
                               floor)])
    side = 0.59
    radiance = 10.0 / (math.pi * side * side)
    light = emitter(gltf, "area light", (radiance, radiance, radiance))
    gltf.doc["materials"][light]["extras"] = {"lightOnly": True}
    h = side / 2
    add_quads(gltf, "area light", [([(-h, 2.0, -h), (h, 2.0, -h), (h, 2.0, h), (-h, 2.0, h)], (0, -1, 0), light)])
    look_at_camera(gltf, "down", (0.0, 1.0, 0.0), (0.0, 0.0, 0.0), 5.0, up=(0.0, 0.0, 1.0))
    gltf.write("cycles_calibration.gltf")


def lit_crease():
    """A 1.5 cm slab standing on a floor, 2 m long and 1.5 m high, its end face toward +x (decision 0101: the
    Backrooms' thin wall, whose end an emissive sphere lights), and a small bright emitter 40 cm from the end, tilted
    down toward its base. The camera looks at the end face's base with a 4 degree field, so the view spans about 4 cm
    and most GI sample points lie within ReSTIR GI's reconnection distance (1 cm) of some receiver: the GI reuse tests
    see whether that test holds both ways. (It doesn't reproduce the Backrooms' runaway, even at 0.2 mm a pixel.)"""
    gltf = Gltf()
    floor = lambert(gltf, "floor", (0.6, 0.55, 0.5))
    wall = lambert(gltf, "wall", (0.75, 0.75, 0.7))
    add_quads(gltf, "floor", [([(-2.0, 0.0, -2.0), (2.0, 0.0, -2.0), (2.0, 0.0, 2.0), (-2.0, 0.0, 2.0)], (0, 1, 0),
                               floor)])
    slab = [(corners, normal, wall)
            for _, corners, normal in box_faces((-2.0, 0.0, 0.0), (0.0, 1.5, 0.015), skip=("-x", "-y"))]
    add_quads(gltf, "slab", slab)
    light = emitter(gltf, "light", (60.0, 55.0, 45.0))
    facing = normalize((-0.8, -0.6, 0.0))
    up = normalize((-0.6, 0.8, 0.0))  # in the emitter's plane, perpendicular to z
    center = (0.4, 0.35, 0.0)
    corners = [tuple(center[i] + (sz * 0.1 if i == 2 else 0.0) + sy * 0.1 * up[i] for i in range(3))
               for sz, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    add_quads(gltf, "light", [(corners, facing, light)])
    look_at_camera(gltf, "crease camera", (0.6, 0.25, 0.3), (0.0, 0.0, 0.0075), 4.0)
    gltf.write("lit_crease.gltf")


if __name__ == "__main__":
    cornell_box()
    alpha_quad()
    textured_quad()
    mirror_shares()
    instancing()
    skinned_bar()
    white_furnace()
    glass_furnace()
    glass_spheres()
    glass_spheres(smooth_shaded=True)
    colored_glass()
    colored_glass(pane=True)
    colored_glass(pane=True, panes=2)
    glass_slab_floor()
    glass_slab_floor(colored=True)
    dispersive_glass()
    dispersive_glass(metal_plate=True)
    dispersive_glass(mirrored=True)
    dispersive_glass(brilliant=True)
    thin_glass()
    thin_glass(invisible=True)
    gray_furnace()
    integrating_sphere()
    smooth_sphere()
    thin_wall()
    grazing_emitter()
    tiny_emitter()
    mirror_corridor()
    brushed_metal()
    brushed_metal("glossy_curves", 0.0)
    brushed_metal("skinned_curves", 0.0, skinned=True)
    stretched_mirrors()
    clear_coat()
    clear_coat(pane=True)
    coat_mirrors()
    coat_parallax()
    coat_views()
    many_lights()
    textured_emitter()
    light_groups()
    streamed_lamp()
    spotlight()
    moving_lights()
    terminator_sphere()
    grazing_mirror()
    sponza_lights()
    light_through_slot()
    thin_pole()
    corner_room()
    glossy_floor()
    bumpy_wall()
    bumpy_floor()
    glossy_bumps()
    mirror_room()
    curved_mirror_room()
    curved_mirror_room(back=True)
    glass_room()
    glass_room(light_only=True)
    glass_seams()
    glowing_glass()
    mirror_copies()
    mirror_pane()
    dispersive_mirror()
    glass_on_emitter()
    mirrored_glass_fallback()
    glass_guide()
    sheer_curtain()
    crossing_object()
    door_rooms()
    spinning_fan()
    swinging_lamp()
    waving_figure()
    calabi_yau()
    calabi_yau(alone=True)
    light_only_scene(True)
    light_only_scene(False)
    light_only_glossy()
    receive_only_scene("receive", 0.5, "receive_only.gltf")
    receive_only_scene("black", 0.5, "receive_only_black.gltf")
    receive_only_scene("receive", 0.0, "receive_only_dark.gltf")
    receive_only_scene("ordinary", 0.0, "receive_only_dark_twin.gltf")
    cycles_calibration()
    lit_crease()
