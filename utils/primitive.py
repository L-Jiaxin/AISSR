import torch
from pytorch3d.utils import ico_sphere
from pytorch3d.structures.meshes import Meshes
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.transforms import quaternion_apply


def fexp(x, p):
    if not isinstance(p, float):
        p = p.repeat_interleave(x.shape[2], dim=2)
    return torch.sign(x) * (x.abs().pow(p))


def sample_prim(vectors, n_sample: int = 500, level: int = 3, output: str = 'pc', prim_type='dsq'):
    """
        Input:
            vectors: parameters of deformable superquadrics, [B, n_prim, n_params].

            n_sample: sample n_sample points from each deformable superquadric.

            level: Pytorch3d, integer specifying the number of iterations for subdivision of the mesh faces.

            output: return point clouds or meshes.

            prim_type: 'cube', 'sq'(superquadric), 'dsq' (deformable superquadric).
        Return:
            point clouds: [bn, n_prim, n_sample, 3] OR meshes: vertexs, [bn, n_prim, n_verts, 3] , faces, [bn, n_prim, n_faces, 3]
    """

    assert prim_type in ['cube', 'sq', 'dsq']

    if vectors.ndim == 2:
        vectors = vectors.unsqueeze(0)
    bn, n_prim, _ = vectors.shape
    device = vectors.device

    trans = vectors[..., 0:3].unsqueeze(-2)
    rotate = vectors[..., 3:7].unsqueeze(-2)
    prim_params = vectors[..., 7:16]
    prim_params = prim_params.unsqueeze(-2)

    a1, a2, a3, e1, e2, kx, ky, b_temp, alpha = torch.split(prim_params, 1, dim=-1)
    b = b_temp / torch.maximum(a1, a2)

    spheres = ico_sphere(level=level, device=device)
    verts = spheres.verts_list()[0][None, None, :, :].repeat(bn, n_prim, 1, 1)
    faces = spheres.faces_list()[0][None, None, :, :].repeat(bn, n_prim, 1, 1)

    eta = torch.asin(verts[..., 2:3])
    omega = torch.atan2(verts[..., 1:2], verts[..., 0:1])
    n_verts = verts.shape[2]
    n_faces = faces.shape[2]

    if prim_type == 'cube':
        e1, e2 = 0.5, 0.5

    # parametric equation
    x = a1 * fexp(eta.cos(), e1) * fexp(omega.cos(), e2)
    y = a2 * fexp(eta.cos(), e1) * fexp(omega.sin(), e2)
    z = a3 * fexp(eta.sin(), e1)

    if prim_type == 'dsq':
        # tapering
        fx = z * kx / a3 + 1
        fy = z * ky / a3 + 1
        x = x * fx
        y = y * fy

        # bending
        gamma = z * b
        r = torch.cos(alpha - torch.atan2(y, x)) * torch.sqrt(x.pow(2) + y.pow(2))
        R = 1 / b - torch.cos(gamma) * (1 / b - r)
        x = x + alpha.cos() * (R - r)
        y = y + alpha.sin() * (R - r)
        z = torch.sin(gamma) * (1 / b - r)

    # rotation translation
    xyz = torch.concat((x, y, z), dim=-1)

    xyz = quaternion_apply(quaternion=rotate, point=xyz) + trans

    if output == 'pc':
        mesh_sq = Meshes(verts=xyz.view(-1, n_verts, 3), faces=faces.view(-1, n_faces, 3))
        xyz_sample = sample_points_from_meshes(mesh_sq, num_samples=n_sample)
        return xyz_sample.view(bn, n_prim, n_sample, 3)
    else:
        return xyz, faces


if __name__ == '__main__':
    import open3d as o3d

    vectors_dsq1 = torch.tensor(
        [[[0.4353, 0.5989, 0.5204, 0.9375, -0.0411, 0.2700, 0.2155, 0.4921, 0.6165,
           0.4940, 1.2269, 0.7332, -0.0935, -0.0468, 0.3444, -0.1559, 0.5472]]])
    vectors_dsq2 = torch.tensor(
        [[[1.4619, 0.2993, 1.1592, 0.1562, -0.3847, -0.0527, 0.9082, 0.4114, 0.4293,
           0.5870, 1.2286, 1.0345, 0.4526, -0.5329, 0.3492, -0.5427, 0.4275]]])

    vertexs, faces = sample_prim(vectors_dsq1, output='mesh')
    xyz = sample_prim(vectors_dsq2, output='pc')

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertexs[0, 0, :, :].numpy())
    mesh.triangles = o3d.utility.Vector3iVector(faces[0, 0, :, :].numpy())
    mesh.paint_uniform_color([0.2, 0.5, 0.5])

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(xyz[0, 0, :, :].numpy())

    o3d.visualization.draw_geometries([mesh, pc])