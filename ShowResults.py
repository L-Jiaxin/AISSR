import os
import math
import numpy as np
import open3d as o3d
from typing import Literal
from screeninfo import get_monitors
import open3d.visualization.gui as gui

ShadowDict = {
    'DARK_SHADOWS': o3d.visualization.rendering.Open3DScene.LightingProfile.DARK_SHADOWS,
    'HARD_SHADOWS': o3d.visualization.rendering.Open3DScene.LightingProfile.HARD_SHADOWS,
    'MED_SHADOWS': o3d.visualization.rendering.Open3DScene.LightingProfile.MED_SHADOWS,
    'NO_SHADOWS': o3d.visualization.rendering.Open3DScene.LightingProfile.NO_SHADOWS,
    'SOFT_SHADOWS': o3d.visualization.rendering.Open3DScene.LightingProfile.SOFT_SHADOWS,
}


def points2spheres(point_cloud, radius: float = 0.008):
    points = np.asarray(point_cloud.points)
    sphere_mesh = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=5)

    n_point = len(points)
    n_vertex = len(sphere_mesh.vertices)
    n_triangle = len(sphere_mesh.triangles)

    vertices = np.tile(sphere_mesh.vertices, (n_point, 1))
    offsets = np.repeat(points, n_vertex, axis=0)

    vertices += offsets

    vertex_offsets = np.repeat(np.arange(0, n_vertex * n_point, n_vertex), n_triangle)
    triangles = np.tile(sphere_mesh.triangles, (n_point, 1)) + vertex_offsets[:, np.newaxis]

    pc_mesh = o3d.geometry.TriangleMesh()
    pc_mesh.vertices = o3d.utility.Vector3dVector(vertices)
    pc_mesh.triangles = o3d.utility.Vector3iVector(triangles)

    colors_from_pc = np.asarray(point_cloud.colors)
    if len(colors_from_pc) == n_point:
        sphere_colors = np.repeat(colors_from_pc, n_vertex, axis=0)
        pc_mesh.vertex_colors = o3d.utility.Vector3dVector(sphere_colors)
    return pc_mesh


def read_geometry(file_path):
    mesh = o3d.io.read_triangle_mesh(file_path)
    if mesh.has_triangles():
        return mesh
    else:
        pc = o3d.io.read_point_cloud(file_path)
        pc = points2spheres(pc)
        return pc


def on_layout(GUI, scene_list, num_rows):
    r = GUI.content_rect
    n_scene = len(scene_list)
    if n_scene <= 2:
        num_rows = 1

    num_cols = math.ceil(n_scene / num_rows)
    n_scene_new = num_cols * num_rows

    if n_scene < n_scene_new:
        for i in range(n_scene_new - n_scene):
            scene_list.append(scene_list[-1])

    batch_width = r.width / num_cols
    batch_height = r.height / num_rows

    for i in range(num_rows):
        for j in range(num_cols):
            scene_list[j + num_cols * i].frame = gui.Rect(
                r.x + batch_width * j + j,
                r.y + batch_height * i + i,
                batch_width, batch_height)


def create_scene(
        index: int, geometry, GUI,
        shadow: Literal['DARK_SHADOWS', 'HARD_SHADOWS', 'MED_SHADOWS', 'NO_SHADOWS', 'SOFT_SHADOWS'] = 'DARK_SHADOWS',
        shader: Literal['defaultLit', 'defaultUnlit', 'unlitLine', 'unlitGradient', 'unlitSolidColor'] = 'defaultLit'
):
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = shader
    mat.base_color = list(np.array([255, 190, 122, 255]) / 255)

    scene_widget = o3d.visualization.gui.SceneWidget()
    scene_widget.scene = o3d.visualization.rendering.Open3DScene(GUI.renderer)
    scene_widget.scene.set_background(np.array([255.0, 255.0, 255.0, 1.0]))
    scene_widget.scene.set_lighting(ShadowDict[shadow], (0.577, -0.577, -0.577))
    scene_widget.scene.add_geometry(str(index), geometry, mat)

    look_at = ([0, 0, 0], [-0.6, 0.5, -0.6], [0, 1, 0])
    scene_widget.look_at(*look_at)

    return scene_widget


def view_from_geometries(
        geometries: list, num_rows: int,
        shadow: Literal['DARK_SHADOWS', 'HARD_SHADOWS', 'MED_SHADOWS', 'NO_SHADOWS', 'SOFT_SHADOWS'] = 'HARD_SHADOWS',
        shader: Literal['defaultLit', 'defaultUnlit', 'unlitLine', 'unlitGradient', 'unlitSolidColor'] = 'defaultLit'
):
    monitors = get_monitors()[0]
    monitors_width = monitors.width
    monitors_height = monitors.height

    x = y = -1

    o3d.visualization.gui.Application.instance.initialize()
    GUI = o3d.visualization.gui.Application.instance.create_window(width=monitors_width, height=monitors_height, x=x, y=y)
    scene_list = []
    for i in range(len(geometries)):
        geometry = geometries[i]

        if geometry is None:
            geometry = o3d.geometry.TriangleMesh.create_sphere()

        scene_list.append(
            create_scene(
                index=i, geometry=geometry, GUI=GUI, shadow=shadow, shader=shader)
        )
        GUI.add_child(scene_list[i])
    GUI.set_on_layout(on_layout(GUI, scene_list, num_rows=num_rows))
    o3d.visualization.gui.Application.instance.run()


def view_final(result_path: str, num_rand: int = 2, indexs=None,
             file_extension_list=None):
    if file_extension_list is None:
        file_extension_list = [
            '_instance.ply', '_instance_exist.ply', '_instance_all.ply',
            '_semantic.ply', '_semantic_exist.ply', '_repeat_exist.ply'
        ]
    if indexs is None:
        assert num_rand >= 1
        indexs_airplane = np.random.randint(low=0, high=808, size=(num_rand,))
        indexs_chair = np.random.randint(low=808, high=2125, size=(num_rand,))
        indexs_table = np.random.randint(low=2125, high=3804, size=(num_rand,))
        indexs_animal = np.random.randint(low=3804, high=3933, size=(num_rand,))
        indexs = np.concatenate((indexs_airplane, indexs_chair, indexs_table, indexs_animal), axis=0)
    indexs = [3, 6, 19, 160, 1007, 1014, 1015, 1082, 1104, 2507, 2533, 2564, 2599, 3847, 3927, 3909]

    path = os.path.join(result_path, 'final')

    geometries = []
    for file_extension in file_extension_list:
        for index in indexs:
            file_path = os.path.join(path, str(index) + file_extension)
            geometry = read_geometry(file_path)
            geometries.append(geometry)

    view_from_geometries(geometries=geometries, num_rows=len(file_extension_list), shadow='SOFT_SHADOWS', shader='defaultLit')



def view_validation(result_path: str,  indexs=None):

    file_extension_list = [
        '_instance.ply', '_instance_exist.ply', '_instance_all.ply',
        '_semantic.ply', '_semantic_exist.ply', '_repeat_exist.ply'
    ]

    path = os.path.join(result_path, 'process')

    geometries = []
    for file_extension in file_extension_list:
        for index in indexs:
            process_list = os.listdir(path)
            for process in process_list:
                file_path = os.path.join(path, process, str(index) + file_extension)
                geometry = read_geometry(file_path)
                geometries.append(geometry)


    view_from_geometries(geometries=geometries, num_rows=len(file_extension_list), shadow='SOFT_SHADOWS', shader='defaultLit')


if __name__ == '__main__':
    result_path = "./results"

    # view_final(result_path=result_path)  ## view final results

    view_validation(result_path=result_path, indexs=[1,])  ## view validation results
