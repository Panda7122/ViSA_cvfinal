# encoding: utf-8

import os
import os.path as osp
import glob

from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.data.datasets.bases import ImageDataset

import pdb

__all__ = ['CARGO', ]


@DATASET_REGISTRY.register()
class CARGO(ImageDataset):
    dataset_dir = "CARGO"
    dataset_name = 'cargo'

    def __init__(self, root='datasets', **kwargs):
        self.root = root
        self.data_dir = osp.join(root, self.dataset_dir)

        self.train_dir = osp.join(self.data_dir, 'train')
        self.query_dir = osp.join(self.data_dir, 'query')
        self.gallery_dir = osp.join(self.data_dir, 'gallery')

        train = self.process_dir(self.train_dir, is_train=True)
        query = self.process_dir(self.query_dir, is_train=False)
        gallery = self.process_dir(self.gallery_dir, is_train=False)

        super().__init__(train, query, gallery, **kwargs)

    def process_dir(self, dir_path, is_train=True):
        img_paths = []
        for cam_index in range(13):
            img_paths = img_paths + glob.glob(osp.join(dir_path, f'Cam{cam_index + 1}', '*.jpg'))

        data = []
        for img_path in img_paths:
            pid = int(img_path.split('/')[-1].split('_')[2])
            camid = int(img_path.split('/')[-1].split('_')[0][3:])
            viewid = 'Aerial' if camid <= 5 else 'Ground'
            camid -= 1  # index starts from 0

            if is_train:
                pid = self.dataset_name + "_" + str(pid)
                camid = self.dataset_name + "_" + str(camid)
            data.append((img_path, pid, camid, viewid))
        return data


@DATASET_REGISTRY.register()
class CARGO_AA(ImageDataset):
    dataset_dir = "CARGO"
    dataset_name = 'cargo_aa'

    def __init__(self, root='datasets', **kwargs):
        self.root = root
        self.data_dir = osp.join(root, self.dataset_dir)

        self.train_dir = osp.join(self.data_dir, 'train')
        self.query_dir = osp.join(self.data_dir, 'query')
        self.gallery_dir = osp.join(self.data_dir, 'gallery')

        train = self.process_dir(self.train_dir, is_train=True)
        query = self.process_dir(self.query_dir, is_train=False)
        gallery = self.process_dir(self.gallery_dir, is_train=False)

        super().__init__(train, query, gallery, **kwargs)

    def process_dir(self, dir_path, is_train=True):
        img_paths = []
        for cam_index in range(13):
            img_paths = img_paths + glob.glob(osp.join(dir_path, f'Cam{cam_index + 1}', '*.jpg'))

        data = []
        for img_path in img_paths:
            pid = int(img_path.split('/')[-1].split('_')[2])
            camid = int(img_path.split('/')[-1].split('_')[0][3:])
            viewid = 'Aerial' if camid <= 5 else 'Ground'
            camid -= 1  # index starts from 0
            if viewid == 'Ground':
                continue
            if is_train:
                pid = self.dataset_name + "_" + str(pid)
                camid = self.dataset_name + "_" + str(camid)
            data.append((img_path, pid, camid, viewid))
        return data


@DATASET_REGISTRY.register()
class CARGO_GG(ImageDataset):
    dataset_dir = "CARGO"
    dataset_name = 'cargo_gg'

    def __init__(self, root='datasets', **kwargs):
        self.root = root
        self.data_dir = osp.join(root, self.dataset_dir)

        self.train_dir = osp.join(self.data_dir, 'train')
        self.query_dir = osp.join(self.data_dir, 'query')
        self.gallery_dir = osp.join(self.data_dir, 'gallery')

        train = self.process_dir(self.train_dir, is_train=True)
        query = self.process_dir(self.query_dir, is_train=False)
        gallery = self.process_dir(self.gallery_dir, is_train=False)

        super().__init__(train, query, gallery, **kwargs)

    def process_dir(self, dir_path, is_train=True):
        img_paths = []
        for cam_index in range(13):
            img_paths = img_paths + glob.glob(osp.join(dir_path, f'Cam{cam_index + 1}', '*.jpg'))

        data = []
        for img_path in img_paths:
            pid = int(img_path.split('/')[-1].split('_')[2])
            camid = int(img_path.split('/')[-1].split('_')[0][3:])
            viewid = 'Aerial' if camid <= 5 else 'Ground'
            if viewid == 'Aerial':
                continue
            camid -= 1  # index starts from 0

            if is_train:
                pid = self.dataset_name + "_" + str(pid)
                camid = self.dataset_name + "_" + str(camid)
            data.append((img_path, pid, camid, viewid))
        return data


@DATASET_REGISTRY.register()
class CARGO_AG(ImageDataset):
    dataset_dir = "CARGO"
    dataset_name = 'cargo_ag'

    def __init__(self, root='datasets', **kwargs):
        self.root = root
        self.data_dir = osp.join(root, self.dataset_dir)

        self.train_dir = osp.join(self.data_dir, 'train')
        self.query_dir = osp.join(self.data_dir, 'query')
        self.gallery_dir = osp.join(self.data_dir, 'gallery')

        train = self.process_dir(self.train_dir, is_train=True)
        query = self.process_dir(self.query_dir, is_train=False,view='Aerial')
        gallery = self.process_dir(self.gallery_dir, is_train=False,view='Ground')

        super().__init__(train, query, gallery, **kwargs)

    def process_dir(self, dir_path, is_train=True, view='all'):
        img_paths = []
        for cam_index in range(13):
            img_paths = img_paths + glob.glob(osp.join(dir_path, f'Cam{cam_index + 1}', '*.jpg'))

        data = []
        for img_path in img_paths:
            pid = int(img_path.split('/')[-1].split('_')[2])
            camid = int(img_path.split('/')[-1].split('_')[0][3:])
            viewid = 'Aerial' if camid <= 5 else 'Ground'
            camid = 1 if camid <= 5 else 2
            camid -= 1  # index starts from 0
            
            if view!='all' and viewid !=view:
                continue

            if is_train:
                pid = self.dataset_name + "_" + str(pid)
                camid = self.dataset_name + "_" + str(camid)
            data.append((img_path, pid, camid, viewid))
        return data

@DATASET_REGISTRY.register()
class CARGO_GA(ImageDataset):
    dataset_dir = "CARGO"
    dataset_name = 'cargo_ag'

    def __init__(self, root='datasets', **kwargs):
        self.root = root
        self.data_dir = osp.join(root, self.dataset_dir)

        self.train_dir = osp.join(self.data_dir, 'train')
        self.query_dir = osp.join(self.data_dir, 'query')
        self.gallery_dir = osp.join(self.data_dir, 'gallery')

        train = self.process_dir(self.train_dir, is_train=True)
        query = self.process_dir(self.query_dir, is_train=False,view='Ground')
        gallery = self.process_dir(self.gallery_dir, is_train=False,view='Aerial')

        super().__init__(train, query, gallery, **kwargs)

    def process_dir(self, dir_path, is_train=True, view='all'):
        img_paths = []
        for cam_index in range(13):
            img_paths = img_paths + glob.glob(osp.join(dir_path, f'Cam{cam_index + 1}', '*.jpg'))

        data = []
        for img_path in img_paths:
            pid = int(img_path.split('/')[-1].split('_')[2])
            camid = int(img_path.split('/')[-1].split('_')[0][3:])
            viewid = 'Aerial' if camid <= 5 else 'Ground'
            camid = 1 if camid <= 5 else 2
            camid -= 1  # index starts from 0
            
            if view!='all' and viewid !=view:
                continue

            if is_train:
                pid = self.dataset_name + "_" + str(pid)
                camid = self.dataset_name + "_" + str(camid)
            data.append((img_path, pid, camid, viewid))
        return data

# ---- validation split: hold out 10% of *train* identities so model selection never touches the test set ----
def _cargo_val_pids(train_dir, frac=0.1, seed=0):
    import random
    pids = sorted({int(osp.basename(p).split('_')[2]) for p in glob.glob(osp.join(train_dir, 'Cam*', '*.jpg'))})
    return set(random.Random(seed).sample(pids, int(len(pids) * frac)))


@DATASET_REGISTRY.register()
class CARGO_TRV(CARGO):
    """CARGO train minus the held-out validation identities (use as DATASETS.NAMES)."""

    def __init__(self, root='datasets', **kwargs):
        self.root = root
        self.data_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.data_dir, 'train')
        val = {f"{self.dataset_name}_{p}" for p in _cargo_val_pids(self.train_dir)}
        train = [x for x in self.process_dir(self.train_dir, is_train=True) if x[1] not in val]
        ImageDataset.__init__(self, train, [], [], **kwargs)


@DATASET_REGISTRY.register()
class CARGO_VAL(CARGO):
    """ALL protocol on held-out train ids: query = first image of each (id, camera), gallery = the rest."""

    def __init__(self, root='datasets', **kwargs):
        self.root = root
        self.data_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.data_dir, 'train')
        val = _cargo_val_pids(self.train_dir)
        items = sorted(x for x in self.process_dir(self.train_dir, is_train=False) if x[1] in val)
        query, gallery, seen = [], [], set()
        for x in items:
            (gallery if (x[1], x[2]) in seen else query).append(x)
            seen.add((x[1], x[2]))
        ImageDataset.__init__(self, [], query, gallery, **kwargs)


@DATASET_REGISTRY.register()
class CARGO_VAL_AG(CARGO_AG):
    """A->G protocol on held-out train ids: query = aerial images, gallery = ground images."""

    def __init__(self, root='datasets', **kwargs):
        self.root = root
        self.data_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.data_dir, 'train')
        val = _cargo_val_pids(self.train_dir)
        keep = lambda v: [x for x in self.process_dir(self.train_dir, is_train=False, view=v) if x[1] in val]
        ImageDataset.__init__(self, [], keep('Aerial'), keep('Ground'), **kwargs)


# The plain val gallery has only 250 identities (~2.5k images), so mAP saturates near 93 while the
# test gallery has 2,500 identities (~50k images). The *_DIS variants add every CARGO_TRV training
# image as a distractor, giving a test-sized gallery without touching the test set.
def _cargo_trv_items(dataset, train_dir, view='all'):
    val = _cargo_val_pids(train_dir)
    if view == 'all':
        items = dataset.process_dir(train_dir, is_train=False)
    else:
        items = dataset.process_dir(train_dir, is_train=False, view=view)
    return [x for x in items if x[1] not in val]


@DATASET_REGISTRY.register()
class CARGO_VAL_DIS(CARGO_VAL):
    """CARGO_VAL with all CARGO_TRV images added to the gallery as distractors."""

    def __init__(self, root='datasets', **kwargs):
        super().__init__(root=root, **kwargs)
        self._gallery = self._gallery + _cargo_trv_items(self, self.train_dir)


@DATASET_REGISTRY.register()
class CARGO_VAL_AG_DIS(CARGO_VAL_AG):
    """CARGO_VAL_AG with all ground-view CARGO_TRV images added to the gallery as distractors."""

    def __init__(self, root='datasets', **kwargs):
        super().__init__(root=root, **kwargs)
        self._gallery = self._gallery + _cargo_trv_items(self, self.train_dir, view='Ground')
