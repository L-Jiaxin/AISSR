import os
import torch
import pytorch3d as p3d
from typing import Union
from pytorch3d.io import IO
from utils.primitive import sample_prim
from pytorch3d.renderer import TexturesVertex
from pytorch3d.structures import Meshes, join_meshes_as_scene

Colors = [
    [0.9019607843137255, 0.09803921568627451, 0.29411764705882354],
    [0.23529411764705882, 0.7058823529411765, 0.29411764705882354],
    [1.0, 0.8823529411764706, 0.09803921568627451],
    [0.2627450980392157, 0.38823529411764707, 0.8470588235294118],
    [0.9607843137254902, 0.5098039215686274, 0.19215686274509805],
    [0.9411764705882353, 0.19607843137254902, 0.9019607843137255],
    [0.25882352941176473, 0.8313725490196079, 0.9568627450980393],
    [0.9803921568627451, 0.7450980392156863, 0.8313725490196079],
    [0.5686274509803921, 0.11764705882352941, 0.7058823529411765],
    [0.7490196078431373, 0.9372549019607843, 0.27058823529411763],
    [0.0, 0.0, 0.4588235294117647],
    [0.5019607843137255, 0.0, 0.0],
    [0.6039215686274509, 0.38823529411764707, 0.1411764705882353],
    [0.6666666666666666, 1.0, 0.7647058823529411],
    [0.27450980392156865, 0.6, 0.5647058823529412],
    [0.5019607843137255, 0.5019607843137255, 0.0],
    [0.8627450980392157, 0.7450980392156863, 1.0],
    [1.0, 0.9803921568627451, 0.7843137254901961],
    [1.0, 0.8470588235294118, 0.6941176470588235],
    [0.6627450980392157, 0.6627450980392157, 0.6627450980392157],
    [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]
]

def check_and_create_dirs(dir_list: Union[list[str], str]):
    if isinstance(dir_list, str):
        dir_list = [dir_list]
    for dir in dir_list:
        if not os.path.exists(dir):
            os.makedirs(dir)
            print(dir + ' does not exist. Created.')


def save_pc(point_seg, color_map, save_name):
    xyz_input, label_point = point_seg
    if label_point is not None:
        label_colors = torch.gather(color_map, 0, label_point.unsqueeze(-1).expand(-1, 3))
        point_cloud = p3d.structures.Pointclouds(points=xyz_input[None], features=label_colors[None])
    else:
        point_cloud = p3d.structures.Pointclouds(points=xyz_input[None])

    p3dIO = IO()
    p3dIO.save_pointcloud(point_cloud, path=save_name)


def save_mesh(prim_type, mesh_seg, color_map, save_names, level=3, threshold=0.5, save_all=False):
    def create_mesh(mesh_data):
        verts, faces, colors = mesh_data
        textures = TexturesVertex(verts_features=colors)
        mesh = p3d.structures.Meshes(verts=verts, faces=faces, textures=textures)
        return mesh

    vectors_sq, label_sq = mesh_seg
    n_sq = vectors_sq.shape[0]

    verts, faces = sample_prim(vectors_sq, prim_type=prim_type, level=level, output='vert_face')

    label_colors = torch.gather(color_map, 0, label_sq.unsqueeze(-1).expand(-1, 3))
    colors = label_colors[:, None, :].expand(-1, verts.shape[-2], -1)

    verts = torch.split(verts[0], split_size_or_sections=1, dim=0)
    faces = torch.split(faces[0], split_size_or_sections=1, dim=0)
    colors = torch.split(colors, split_size_or_sections=1, dim=0)

    mesh_datas = [[verts[i], faces[i], colors[i]] for i in range(n_sq)]

    meshes_ext = []
    meshes_all = []
    for i in range(n_sq):
        mesh = create_mesh(mesh_datas[i])
        meshes_all.append(mesh)

        if vectors_sq.shape[-1] in [6, 10, 13, 17]:
            if vectors_sq[i][-1] > threshold:
                meshes_ext.append(mesh)

    meshes_all = join_meshes_as_scene(meshes_all)
    meshes_ext = join_meshes_as_scene(meshes_ext) if len(meshes_ext) != 0 else meshes_all

    p3dIO = IO()
    p3dIO.save_mesh(meshes_ext, path=save_names[0])
    if save_all:
        p3dIO.save_mesh(meshes_all, path=save_names[1])


def save_visualization(path_visual, prefix, point_data, mesh_data, color_map, prim_type, level):
    # Save point cloud visualization
    save_name = f"{path_visual}_{prefix}.ply"
    save_pc(point_data, color_map, save_name)

    # Save mesh visualization
    save_names = [f"{path_visual}_{prefix}_exist.ply", f"{path_visual}_{prefix}_all.ply"]
    save_mesh(prim_type, mesh_data, color_map, save_names, level=level)

    return save_name, save_names


def save_results(save_path, id: int, n_prim: int, n_semantic: int, prim_type,
                 point_instance, point_semantic, mesh_instance, mesh_semantic, mesh_repeat, level=2):
    path_visual = os.path.join(save_path, str(id))
    device = point_instance[0].device

    color_map_instance = torch.tensor((Colors[:n_prim]), device=device) * 255  # [n_sq, 3]
    color_map_semantic = torch.tensor((Colors[:n_semantic]), device=device) * 255  # [n_sq, 3]

    #### instance point cloud and mesh
    save_name = path_visual + "_instance.ply"
    save_pc(point_instance, color_map_instance, save_name)
    save_names = [path_visual + "_instance_exist.ply", path_visual + "_instance_all.ply"]
    save_mesh(prim_type, mesh_instance, color_map_instance, save_names, level=level, save_all=True)

    #### semantic point cloud and mesh
    save_name = path_visual + "_semantic.ply"
    save_pc(point_semantic, color_map_semantic, save_name)
    save_names = [path_visual + "_semantic_exist.ply", ]
    save_mesh(prim_type, mesh_semantic, color_map_semantic, save_names, level=level)

    #### repeat primitive mesh
    save_names = [path_visual + "_repeat_exist.ply", ]
    save_mesh(prim_type, mesh_repeat, color_map_semantic, save_names, level=level)
