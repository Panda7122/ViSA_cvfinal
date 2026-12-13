# encoding: utf-8
"""
@author:  xingyu liao
@contact: sherlockliao01@gmail.com
"""

# based on
# https://github.com/PyRetri/PyRetri/blob/master/pyretri/index/re_ranker/re_ranker_impl/query_expansion.py

import numpy as np
import torch
import torch.nn.functional as F


def aqe(query_feat: torch.tensor, gallery_feat: torch.tensor,
        qe_times: int = 1, qe_k: int = 10, alpha: float = 3.0, gallery_only: bool = False):
    """
    Combining the retrieved topk nearest neighbors with the original query and doing another retrieval.
    c.f. https://www.robots.ox.ac.uk/~vgg/publications/papers/chum07b.pdf
    Args :
        query_feat (torch.tensor):
        gallery_feat (torch.tensor):
        qe_times (int): number of query expansion times.
        qe_k (int): number of the neighbors to be combined.
        alpha (float):
    """
    if gallery_only:
        return _aqe_gallery_only(query_feat, gallery_feat, qe_times, qe_k, alpha)
    num_query = query_feat.shape[0]
    all_feat = torch.cat((query_feat, gallery_feat), dim=0)
    norm_feat = F.normalize(all_feat, p=2, dim=1)

    all_feat = all_feat.numpy()
    for i in range(qe_times):
        all_feat_list = []
        sims = torch.mm(norm_feat, norm_feat.t())
        sims = sims.data.cpu().numpy()
        for sim in sims:
            init_rank = np.argpartition(-sim, range(1, qe_k + 1))
            weights = sim[init_rank[:qe_k]].reshape((-1, 1))
            weights = np.power(weights, alpha)
            all_feat_list.append(np.mean(all_feat[init_rank[:qe_k], :] * weights, axis=0))
        all_feat = np.stack(all_feat_list, axis=0)
        norm_feat = F.normalize(torch.from_numpy(all_feat), p=2, dim=1)

    query_feat = torch.from_numpy(all_feat[:num_query])
    gallery_feat = torch.from_numpy(all_feat[num_query:])
    return query_feat, gallery_feat


@torch.no_grad()
def _aqe_gallery_only(query_feat, gallery_feat, qe_times=1, qe_k=10, alpha=3.0):
    """
    alpha-QE where every feature is expanded only with itself + its nearest GALLERY neighbours, as in the
    original query expansion (Chum et al. 2007: expand with retrieved database items) / DBA.
    The fastreid default pools queries and gallery together, so on query sets that contain many
    same-view images of other identities (e.g. LAGPeR A2G: all aerial queries) a query is averaged
    with other people's queries, which lowers Rank-1.
    """
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    q, g = query_feat.float().to(dev), gallery_feat.float().to(dev)
    nq = q.size(0)
    for _ in range(qe_times):
        qn, gn = F.normalize(q, dim=1), F.normalize(g, dim=1)
        new = []
        for feats, norms, is_query in ((q, qn, True), (g, gn, False)):
            out = []
            for s in range(0, feats.size(0), 4096):
                sims = norms[s:s + 4096] @ gn.t()                                 # [b, G]
                if is_query:   # itself (sim 1) + (k-1) gallery neighbours
                    w, idx = sims.topk(qe_k - 1, dim=1)
                    nb = torch.cat([feats[s:s + 4096, None], g[idx]], 1)
                    w = torch.cat([torch.ones_like(w[:, :1]), w], 1)
                else:          # gallery item: top-k in the gallery already contains itself
                    w, idx = sims.topk(qe_k, dim=1)
                    nb = g[idx]
                out.append((nb * w.clamp(min=0).pow(alpha).unsqueeze(-1)).mean(1))
            new.append(torch.cat(out))
        q, g = new
    return q.cpu(), g.cpu()
