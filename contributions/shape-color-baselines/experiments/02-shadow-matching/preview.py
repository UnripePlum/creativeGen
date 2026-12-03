"""Diagnostic previews of the exported mesh and its wall projections."""

from math import cos, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from voxel_mesh import wall_shadow


def lettering(size):
    return ImageFont.truetype("arial.ttf", size) if _has_arial() else ImageFont.load_default(size)


def _has_arial():
    try:
        ImageFont.truetype("arial.ttf", 12)
    except OSError:
        return False
    return True


def body_view(vertices, faces, yaw):
    theta, pitch = radians(yaw + 32), radians(20)
    horizontal = np.array([cos(theta), sin(theta), 0])
    forward = np.array([-sin(theta), cos(theta), 0])
    toward_camera = cos(pitch) * forward + sin(pitch) * np.array([0, 0, 1])
    upward = np.cross(horizontal, toward_camera)
    screen = np.column_stack((150 + 2.4 * (vertices @ horizontal),
                              139 - 2.4 * (vertices @ upward)))
    triples = vertices[faces[:, :3]]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    depth = (vertices @ toward_camera)[faces].mean(axis=1)
    lightness = normals @ np.array([-0.36, 0.48, 0.8])
    panel = Image.new("RGB", (300, 278), "#eee8d8")
    draw = ImageDraw.Draw(panel)
    for index in np.argsort(depth, kind="stable"):
        if normals[index] @ toward_camera <= 0:
            continue
        shade = 0.56 + 0.36 * max(0, lightness[index])
        color = tuple(round(channel * shade) for channel in (105, 136, 127))
        draw.polygon([tuple(p) for p in screen[faces[index]]], fill=color)
    return panel


def silhouette_panel(mask, size):
    scaled = Image.fromarray(mask).resize(size, Image.Resampling.NEAREST)
    return Image.composite(Image.new("RGB", size, "#282a28"),
                           Image.new("RGB", size, "#fff7df"), scaled)


def mesh_turn(vertices, faces, destination, height, width):
    frames = []
    title, label = lettering(28), lettering(15)
    for angle in range(0, 91, 3):
        frame = Image.new("RGB", (752, 392), "#171d1b")
        draw = ImageDraw.Draw(frame)
        draw.text((22, 15), "A Quarter Turn", font=title, fill="#faf1d9")
        draw.text((22, 62), f"MESH PREVIEW   /   {angle:02d}°", font=label, fill="#b4c7bf")
        draw.text((342, 62), "DIRECTIONAL WALL PROJECTION", font=label, fill="#b4c7bf")
        frame.paste(body_view(vertices, faces, angle), (22, 89))
        shadow = wall_shadow(vertices, faces, angle, height, width)
        frame.paste(silhouette_panel(shadow, (388, 259)), (342, 89))
        draw.text((342, 360), "Fixed directional light   /   Cubical mesh", font=label, fill="#b4c7bf")
        frames.append(frame)
    frames[0].save(destination, save_all=True, append_images=frames[1:],
                   duration=[1200] + [70] * (len(frames) - 2) + [1200], loop=0,
                   optimize=False)


def comparison(candidates, destination):
    width, cell, row_height = 1470, 200, 201
    canvas = Image.new("RGB", (width, 104 + row_height * len(candidates)), "#ecefeb")
    draw = ImageDraw.Draw(canvas)
    draw.text((22, 13), "A Quarter Turn  /  Cross-matched candidates",
              font=lettering(31), fill="#162823")
    headings = ("Key source", "Bird source", "Mesh 0°", "Mesh 90°",
                "Worst from B", "R at same angle", "Key hole at 0°")
    for i, heading in enumerate(headings):
        draw.text((22 + i * cell, 74), heading, fill="#40554d", font=lettering(17))
    for index, candidate in enumerate(candidates):
        y = 104 + index * row_height
        draw.text((22, y), candidate["label"], fill="#162823", font=lettering(19))
        for i, thumbnail in enumerate(candidate["sources"]):
            thumbnail = thumbnail.copy()
            thumbnail.thumbnail((182, 124))
            canvas.paste(thumbnail, (22 + cell * i + (184 - thumbnail.width) // 2, y + 26))
        for i, (mask, caption) in enumerate(candidate["panels"], 2):
            canvas.paste(silhouette_panel(mask, (184, 124)), (22 + cell * i, y + 26))
            draw.text((22 + cell * i, y + 156), caption, fill="#40554d", font=lettering(15))
    canvas.save(destination)
