# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import glob
import os.path as osp
import re
import warnings

from .bases import ImageDataset
from . import DATASET_REGISTRY


@DATASET_REGISTRY.register()

class LAGPeR(ImageDataset):

    dataset_dir = ''
    dataset_name = "lagper"

    def __init__(self, root='datasets', **kwargs):
        # self.root = osp.abspath(osp.expanduser(root))
        self.root = root
        self.dataset_dir = osp.join(self.root, self.dataset_dir)

        # allow alternative directory structure
        self.data_dir = self.dataset_dir
        data_dir = osp.join(self.data_dir, 'LAGPeR')
        print(data_dir)
        if osp.isdir(data_dir):
            self.data_dir = data_dir
        else:
            warnings.warn('The current data structure is deprecated. Please '
                          'put data folders such as "bounding_box_train" under '
                          '"AG-ReID".')

        
        
        self.train_dir = osp.join(self.data_dir, 'bounding_box_train')
        # self.setting_text = osp.join(self.data_dir, 'exp1_A2G.txt')
        # self.setting_text = osp.join(self.data_dir, 'exp2_G2A.txt')
        # self.setting_text = osp.join(self.data_dir, 'exp3_A2G+.txt')
        # self.setting_text = osp.join(self.data_dir, 'exp4_G2A+.txt')
        self.setting_text = osp.join(self.data_dir, 'exp5_G2A+G.txt')

        required_files = [
            self.data_dir,
            self.train_dir,
            self.setting_text
        ]

        self.check_before_run(required_files)

        train = lambda: self.process_dir(self.train_dir)
        query, gallery = self.process_setting_txt(self.data_dir,self.setting_text)

        super(LAGPeR, self).__init__(train, query, gallery, **kwargs)

    def process_dir(self, dir_path, is_train=True):
        img_paths = glob.glob(osp.join(dir_path, '**/*.jpg'))
        pattern = re.compile(r'([-\d]+)_c([-\d]+)')

        data = []
        for img_path in img_paths:
            # print(img_path)
            pid, camid = map(int, pattern.search(img_path).groups())
            
            if camid in [3, 6, 9, 13, 16, 19, 22]: 
                viewid = 'Aerial'
            else:
                viewid = 'Ground'
            if camid > 10: camid-=1
            if pid == -1:
                continue  # junk images are just ignored

            if is_train:
                pid = self.dataset_name + "_" + str(pid)
                camid = self.dataset_name + "_" + str(camid)
            data.append((img_path, pid, camid, viewid))

        return data
    
    def process_setting_txt(self, path, text_path, is_train=True):
        pattern = re.compile(r'([-\d]+)_c([-\d]+)')
        with open(text_path,'r') as f:
            query = []
            gallery = []
            for img_path in f:
                # print(img_path)
                split_p = img_path.split('/')[0]
                split = split_p.split('_')[0]
                img_path = osp.join(path, img_path[:-1])
                if split == 'query':
                    pid, camid = map(int, pattern.search(img_path).groups())
                    if camid in [3, 6, 9, 13, 16, 19, 22]: 
                        viewid = 'Aerial'
                    else:
                        viewid = 'Ground'
                    if camid > 10: camid-=1
                    # if pid == -1:
                    #     continue  # junk images are just ignored
                                       
                    query.append((img_path, pid, camid, viewid))
                else:
                    pid, camid = map(int, pattern.search(img_path).groups())
                    if camid in [3, 6, 9, 13, 16, 19, 22]: 
                        viewid = 'Aerial'
                    else:
                        viewid = 'Ground'
                    if camid > 10: camid-=1
                    # if pid == -1:
                    #     continue  # junk images are just ignored
                                     
                    gallery.append((img_path, pid, camid, viewid))

        return query, gallery


 
@DATASET_REGISTRY.register()
class LAGPeR_A2G(ImageDataset):

    dataset_dir = ''
    dataset_name = "lagper"

    def __init__(self, root='datasets', **kwargs):
        # self.root = osp.abspath(osp.expanduser(root))
        self.root = root
        self.dataset_dir = osp.join(self.root, self.dataset_dir)

        # allow alternative directory structure
        self.data_dir = self.dataset_dir
        data_dir = osp.join(self.data_dir, 'LAGPeR')
        if osp.isdir(data_dir):
            self.data_dir = data_dir
        else:
            warnings.warn('The current data structure is deprecated. Please '
                          'put data folders such as "bounding_box_train" under '
                          '"AG-ReID".')

        
        
        self.train_dir = osp.join(self.data_dir, 'bounding_box_train')
        # self.setting_text = osp.join(self.data_dir, 'exp1_A2G.txt')
        # self.setting_text = osp.join(self.data_dir, 'exp2_G2A.txt')
        self.setting_text = osp.join(self.data_dir, 'exp3_A2G+.txt')
        # self.setting_text = osp.join(self.data_dir, 'exp4_G2A+.txt')
        # self.setting_text = osp.join(self.data_dir, 'exp5_G2A+G.txt')

        required_files = [
            self.data_dir,
            self.train_dir,
            self.setting_text
        ]

        self.check_before_run(required_files)

        train = lambda: self.process_dir(self.train_dir)
        query, gallery = self.process_setting_txt(self.data_dir,self.setting_text)

        super(LAGPeR_A2G, self).__init__(train, query, gallery, **kwargs)

    def process_dir(self, dir_path, is_train=True):
        img_paths = glob.glob(osp.join(dir_path, '**/*.jpg'))
        pattern = re.compile(r'([-\d]+)_c([-\d]+)')

        data = []
        for img_path in img_paths:
            # print(img_path)
            pid, camid = map(int, pattern.search(img_path).groups())
            if camid in [3, 6, 9, 13, 16, 19, 22]: 
                viewid = 'Aerial'
            else:
                viewid = 'Ground'
            if camid > 10: camid-=1
            # if pid == -1:
            #     continue  # junk images are just ignored

            if is_train:
                pid = self.dataset_name + "_" + str(pid)
                camid = self.dataset_name + "_" + str(camid)
            data.append((img_path, pid, camid, viewid))

        return data
    
    def process_setting_txt(self, path, text_path, is_train=True):
        pattern = re.compile(r'([-\d]+)_c([-\d]+)')
        with open(text_path,'r') as f:
            query = []
            gallery = []
            for img_path in f:
                # print(img_path)
                split_p = img_path.split('/')[0]
                split = split_p.split('_')[0]
                img_path = osp.join(path, img_path[:-1])
                if split == 'query':
                    pid, camid = map(int, pattern.search(img_path).groups())
                    if camid in [3, 6, 9, 13, 16, 19, 22]: 
                        viewid = 'Aerial'
                    else:
                        viewid = 'Ground'
                    if camid > 10: camid-=1
                    # if pid == -1:
                    #     continue  # junk images are just ignored
                                       
                    query.append((img_path, pid, camid, viewid))
                else:
                    pid, camid = map(int, pattern.search(img_path).groups())
                    if camid in [3, 6, 9, 13, 16, 19, 22]: 
                        viewid = 'Aerial'
                    else:
                        viewid = 'Ground'
                    if camid > 10: camid-=1
                    # if pid == -1:
                    #     continue  # junk images are just ignored
                                     
                    gallery.append((img_path, pid, camid, viewid))

        return query, gallery

@DATASET_REGISTRY.register()
class LAGPeR_G2A(ImageDataset):
    dataset_dir = ''
    dataset_name = "lagper"

    def __init__(self, root='datasets', **kwargs):
        # self.root = osp.abspath(osp.expanduser(root))
        self.root = root
        self.dataset_dir = osp.join(self.root, self.dataset_dir)

        # allow alternative directory structure
        self.data_dir = self.dataset_dir
        data_dir = osp.join(self.data_dir, 'LAGPeR')
        if osp.isdir(data_dir):
            self.data_dir = data_dir
        else:
            warnings.warn('The current data structure is deprecated. Please '
                          'put data folders such as "bounding_box_train" under '
                          '"AG-ReID".')

        
        
        self.train_dir = osp.join(self.data_dir, 'bounding_box_train')
        # self.setting_text = osp.join(self.data_dir, 'exp1_A2G.txt')
        # self.setting_text = osp.join(self.data_dir, 'exp2_G2A.txt')
        # self.setting_text = osp.join(self.data_dir, 'exp3_A2G+.txt')
        self.setting_text = osp.join(self.data_dir, 'exp4_G2A+.txt')
        # self.setting_text = osp.join(self.data_dir, 'exp5_G2A+G.txt')

        required_files = [
            self.data_dir,
            self.train_dir,
            self.setting_text
        ]

        self.check_before_run(required_files)

        train = lambda: self.process_dir(self.train_dir)
        query, gallery = self.process_setting_txt(self.data_dir,self.setting_text)

        super(LAGPeR_G2A, self).__init__(train, query, gallery, **kwargs)

    def process_dir(self, dir_path, is_train=True):
        img_paths = glob.glob(osp.join(dir_path, '**/*.jpg'))
        pattern = re.compile(r'([-\d]+)_c([-\d]+)')

        data = []
        for img_path in img_paths:
            # print(img_path)
            pid, camid = map(int, pattern.search(img_path).groups())
            if camid in [3, 6, 9, 13, 16, 19, 22]: 
                viewid = 'Aerial'
            else:
                viewid = 'Ground'
            if camid > 10: camid-=1
            if pid == -1:
                continue  # junk images are just ignored

            if is_train:
                pid = self.dataset_name + "_" + str(pid)
                camid = self.dataset_name + "_" + str(camid)
            data.append((img_path, pid, camid, viewid))

        return data
    
    def process_setting_txt(self, path, text_path, is_train=True):
        pattern = re.compile(r'([-\d]+)_c([-\d]+)')
        with open(text_path,'r') as f:
            query = []
            gallery = []
            for img_path in f:
                # print(img_path)
                split_p = img_path.split('/')[0]
                split = split_p.split('_')[0]
                img_path = osp.join(path, img_path[:-1])
                if split == 'query':
                    pid, camid = map(int, pattern.search(img_path).groups())
                    if camid in [3, 6, 9, 13, 16, 19, 22]: 
                        viewid = 'Aerial'
                    else:
                        viewid = 'Ground'
                    if camid > 10: camid-=1
                    # if pid == -1:
                    #     continue  # junk images are just ignored
                                       
                    query.append((img_path, pid, camid, viewid))
                else:
                    pid, camid = map(int, pattern.search(img_path).groups())
                    if camid in [3, 6, 9, 13, 16, 19, 22]: 
                        viewid = 'Aerial'
                    else:
                        viewid = 'Ground'
                    if camid > 10: camid-=1
                    # if pid == -1:
                    #     continue  # junk images are just ignored
                                     
                    gallery.append((img_path, pid, camid, viewid))

        return query, gallery
    
@DATASET_REGISTRY.register()
class LAGPeR_G2AG(ImageDataset):

    dataset_dir = ''
    dataset_name = "lagper"

    def __init__(self, root='datasets', **kwargs):
        # self.root = osp.abspath(osp.expanduser(root))
        self.root = root
        self.dataset_dir = osp.join(self.root, self.dataset_dir)

        # allow alternative directory structure
        self.data_dir = self.dataset_dir
        data_dir = osp.join(self.data_dir, 'LAGPeR')
        if osp.isdir(data_dir):
            self.data_dir = data_dir
        else:
            warnings.warn('The current data structure is deprecated. Please '
                          'put data folders such as "bounding_box_train" under '
                          '"AG-ReID".')

        
        
        self.train_dir = osp.join(self.data_dir, 'bounding_box_train')
        # self.setting_text = osp.join(self.data_dir, 'exp1_A2G.txt')
        # self.setting_text = osp.join(self.data_dir, 'exp2_G2A.txt')
        # self.setting_text = osp.join(self.data_dir, 'exp3_A2G+.txt')
        # self.setting_text = osp.join(self.data_dir, 'exp4_G2A+.txt')
        self.setting_text = osp.join(self.data_dir, 'exp5_G2A+G.txt')

        required_files = [
            self.data_dir,
            self.train_dir,
            self.setting_text
        ]

        self.check_before_run(required_files)

        train = lambda: self.process_dir(self.train_dir)
        query, gallery = self.process_setting_txt(self.data_dir,self.setting_text)

        super(LAGPeR_G2AG, self).__init__(train, query, gallery, **kwargs)

    def process_dir(self, dir_path, is_train=True):
        img_paths = glob.glob(osp.join(dir_path, '**/*.jpg'))
        pattern = re.compile(r'([-\d]+)_c([-\d]+)')

        data = []
        for img_path in img_paths:
            # print(img_path)
            pid, camid = map(int, pattern.search(img_path).groups())
            if camid in [3, 6, 9, 13, 16, 19, 22]: 
                viewid = 'Aerial'
            else:
                viewid = 'Ground'
            if camid > 10: camid-=1
            if pid == -1:
                continue  # junk images are just ignored

            if is_train:
                pid = self.dataset_name + "_" + str(pid)
                camid = self.dataset_name + "_" + str(camid)
            data.append((img_path, pid, camid, viewid))

        return data
    
    def process_setting_txt(self, path, text_path, is_train=True):
        pattern = re.compile(r'([-\d]+)_c([-\d]+)')
        with open(text_path,'r') as f:
            query = []
            gallery = []
            for img_path in f:
                # print(img_path)
                split_p = img_path.split('/')[0]
                split = split_p.split('_')[0]
                img_path = osp.join(path, img_path[:-1])
                if split == 'query':
                    pid, camid = map(int, pattern.search(img_path).groups())
                    if camid in [3, 6, 9, 13, 16, 19, 22]: 
                        viewid = 'Aerial'
                    else:
                        viewid = 'Ground'
                    if camid > 10: camid-=1
                    # if pid == -1:
                    #     continue  # junk images are just ignored
                                       
                    query.append((img_path, pid, camid, viewid))
                else:
                    pid, camid = map(int, pattern.search(img_path).groups())
                    if camid in [3, 6, 9, 13, 16, 19, 22]: 
                        viewid = 'Aerial'
                    else:
                        viewid = 'Ground'
                    if camid > 10: camid-=1
                    # if pid == -1:
                    #     continue  # junk images are just ignored
                                     
                    gallery.append((img_path, pid, camid, viewid))

        return query, gallery


# ---- validation split: 10% of the train identities held out, so LAGPeR choices never touch the test lists ----
def _lagper_val_pids(train_dir, frac=0.1, seed=0):
    import random
    pids = sorted({int(osp.basename(p).split('_')[0]) for p in glob.glob(osp.join(train_dir, '**/*.jpg'))} - {-1})
    return set(random.Random(seed).sample(pids, int(len(pids) * frac)))


def _lagper_scene_val_pids(train_dir, cams=range(4, 10)):
    # every id lives in one camera triplet (scene) and the test uses unseen scenes (cams 14-22),
    # so the scene split holds out scenes 4-6 and 7-9 (753 ids) and trains on 1-3 and 11-13
    return {int(osp.basename(p).split('_')[0]) for p in glob.glob(osp.join(train_dir, '**/*.jpg'))
            if int(osp.basename(p).split('_')[1][1:]) in cams}


def _lagper_dirs(dataset, root):
    dataset.data_dir = osp.join(root, 'LAGPeR')
    dataset.train_dir = osp.join(dataset.data_dir, 'bounding_box_train')


@DATASET_REGISTRY.register()
class LAGPeR_TRV(LAGPeR):
    """LAGPeR train minus the held-out validation identities (use as DATASETS.NAMES)."""
    _val_pids = staticmethod(_lagper_val_pids)

    def __init__(self, root='datasets', **kwargs):
        _lagper_dirs(self, root)
        val = {f"{self.dataset_name}_{p}" for p in self._val_pids(self.train_dir)}
        train = [x for x in self.process_dir(self.train_dir) if x[1] not in val]
        ImageDataset.__init__(self, train, [], [], **kwargs)


class _LAGPeRVal(LAGPeR):
    """Held-out protocol. G->A+G takes one ground query per (id, camera) so the other ground images can stay in
    the gallery; *_DIS adds the LAGPeR_TRV images of the gallery views as distractors (test-sized gallery)."""
    query_view, gallery_views, split_query, distractors = 'Aerial', ('Ground',), False, False
    _val_pids = staticmethod(_lagper_val_pids)

    def __init__(self, root='datasets', **kwargs):
        _lagper_dirs(self, root)
        val_pids = self._val_pids(self.train_dir)
        items = sorted(self.process_dir(self.train_dir, is_train=False))
        query, rest, seen = [], [], set()
        for x in (x for x in items if x[1] in val_pids):
            if x[3] == self.query_view and not (self.split_query and (x[1], x[2]) in seen):
                query.append(x)
                seen.add((x[1], x[2]))
            else:
                rest.append(x)
        gallery = [x for x in rest if x[3] in self.gallery_views]
        if self.distractors:
            gallery += [x for x in items if x[1] not in val_pids and x[3] in self.gallery_views]
        ImageDataset.__init__(self, [], query, gallery, **kwargs)


@DATASET_REGISTRY.register()
class LAGPeR_VAL_A2G(_LAGPeRVal):
    query_view, gallery_views = 'Aerial', ('Ground',)


@DATASET_REGISTRY.register()
class LAGPeR_VAL_G2A(_LAGPeRVal):
    query_view, gallery_views = 'Ground', ('Aerial',)


@DATASET_REGISTRY.register()
class LAGPeR_VAL_G2AG(_LAGPeRVal):
    query_view, gallery_views, split_query = 'Ground', ('Aerial', 'Ground'), True


@DATASET_REGISTRY.register()
class LAGPeR_VAL_A2G_DIS(LAGPeR_VAL_A2G):
    distractors = True


@DATASET_REGISTRY.register()
class LAGPeR_VAL_G2A_DIS(LAGPeR_VAL_G2A):
    distractors = True


@DATASET_REGISTRY.register()
class LAGPeR_VAL_G2AG_DIS(LAGPeR_VAL_G2AG):
    distractors = True


# ---- scene split (LAGPeR_TRS / LAGPeR_VALS_*): held-out scenes, like the test's unseen cameras ----
@DATASET_REGISTRY.register()
class LAGPeR_TRS(LAGPeR_TRV):
    """LAGPeR train on scenes 1-3 and 11-13 only (use as DATASETS.NAMES)."""
    _val_pids = staticmethod(_lagper_scene_val_pids)


@DATASET_REGISTRY.register()
class LAGPeR_VALS_A2G(LAGPeR_VAL_A2G):
    _val_pids = staticmethod(_lagper_scene_val_pids)


@DATASET_REGISTRY.register()
class LAGPeR_VALS_G2A(LAGPeR_VAL_G2A):
    _val_pids = staticmethod(_lagper_scene_val_pids)


@DATASET_REGISTRY.register()
class LAGPeR_VALS_G2AG(LAGPeR_VAL_G2AG):
    _val_pids = staticmethod(_lagper_scene_val_pids)
