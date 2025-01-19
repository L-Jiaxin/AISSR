import os
import torch
import numpy as np
import torch.utils.data as data

class ShapeNetNormal(data.Dataset):

    def __init__(self, root, npoints, split, class_choice):
        super(ShapeNetNormal).__init__()

        self.npoints = npoints
        self.data_dir = []
        self.data_list = []
        for choice in class_choice:
            folder = choice + '/'
            data_list_file = os.path.join(root, choice + '_' + str(split) + '.npy')
            self.data_list.extend(list(np.load(data_list_file)))
            lens = len(np.load(data_list_file))
            self.data_dir.extend(list([os.path.join(root, folder)] * lens))
        self.data_dir = np.squeeze(np.array(self.data_dir))
        self.data_list = np.squeeze(np.array(self.data_list))

    def __getitem__(self, index):

        cur_data = torch.Tensor(np.load(os.path.join(str(self.data_dir[index]), str(self.data_list[index]))))
        cur_points = cur_data[:, 0:3]
        # cur_normals = cur_data[:, 3:]

        choice = torch.randperm(len(cur_points))[:self.npoints]  # resample
        cur_points = cur_points[choice, :]
        # cur_normals = cur_normals[choice, :]

        return cur_points, index

    def __len__(self):
        return self.data_list.shape[0]


class ShapeNetNormalVal(data.Dataset):
    def __init__(self, classes, npoints):
        self.classes = classes
        self.npoints = npoints

        self.data_list = []
        self.data_class = []
        for class_name in self.classes:
            class_name = class_name.lower()
            data1 = os.path.join('./data/validation', class_name + '_val_1' + '.npy')
            data2 = os.path.join('./data/validation', class_name + '_val_2' + '.npy')

            self.data_list.append(data1)
            self.data_list.append(data2)
            self.data_class.append(class_name + '1')
            self.data_class.append(class_name + '2')

        self.data_list = np.squeeze(np.array(self.data_list))

    def __getitem__(self, index):
        cur_data = torch.from_numpy(np.load(str(self.data_list[index]))).float()
        cur_points = cur_data[:, 0:3]
        # cur_normals = cur_data[:, 3:]

        choice = np.random.choice(len(cur_points), self.npoints, replace=True)  # resample
        cur_points = cur_points[choice, :]
        # cur_normals = cur_normals[choice, :]
        cur_cls = self.data_class[index]

        return cur_points, cur_cls

    def __len__(self):
        return self.data_list.shape[0]
