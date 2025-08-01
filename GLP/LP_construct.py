import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import faiss
import numpy as np
from torch_sparse import SparseTensor


def search_faiss(X, Q, k):
    """
    使用FAISS库在GPU上执行k最近邻搜索。

    参数:
    X: numpy数组，表示索引中的向量集合。
    Q: numpy数组，表示查询向量集合。
    k: int，表示要返回的最近邻居的数量。

    返回:
    D : array_like
        Distances of the nearest neighbors, shape (nq, k)
    I : array_like
        Labels of the nearest neighbors, shape (nq, k)
    knn: numpy数组，包含最近邻的索引。
    s: numpy数组，包含查询向量与最近邻之间的距离。
    """
    # 创建标准的GPU资源对象
    res = faiss.StandardGpuResources()
    # 设置默认的空流用于所有设备，以并行化操作
    res.setDefaultNullStreamAllDevices()
    # 设置临时内存为0，以优化内存使用
    res.setTempMemory(0)
    # 使用GPU资源执行k最近邻搜索，采用内积作为距离度量
    distances, idxs = faiss.knn_gpu(res, Q, X, k, metric=faiss.METRIC_INNER_PRODUCT)

    return idxs, distances


def combine_separate_knns(
        knn_im2im,
        sim_im2im,
        knn_im2text,
        sim_im2text,
        num_classes,
):
    knn_im2im = knn_im2im + num_classes  # 给通过图的索引加上一个值(num_classes)，避免与文本索引混淆
    sim_im2im = sim_im2im

    knn = np.concatenate((knn_im2im, knn_im2text), axis=1)  # (nq, k1) + (nq, k2) -> (nq, k1+k2)
    sim = np.concatenate((sim_im2im, sim_im2text), axis=1)

    return knn, sim


def create_separate_graph(unclass_features, class_features, unclass_k, class_k):
    """ 构造邻接矩阵 """
    num_classes = class_features.shape[0]
    device = unclass_features.device
    # assert img_k > 0 and txt_k > 0, "k must be positive integer"
    if unclass_k == 0:
        # 此时表示unclass节点之间不添加连接, 只使用unclass节点与class节点之间计算相似性 进行标签传播
        k_uncls2cls = min(class_k, num_classes)
        knn_im2text, sim_im2text = search_faiss(
            class_features.cpu().numpy(), unclass_features.cpu().numpy(), k=k_uncls2cls
        )
        knn, sim = torch.tensor(knn_im2text, device=device), torch.tensor(sim_im2text, device=device)
    else:
        # 此时表示图像节点之间也存在边连接, 进行标签传播
        k_uncls2uncls = min(unclass_k, unclass_features.shape[0])
        # k_im2im = 10
        knn_im2im, sim_im2im = search_faiss(
            unclass_features.cpu().numpy(), unclass_features.cpu().numpy(), k=k_uncls2uncls
        )  # image2image search

        k_im2text = min(class_k, num_classes)
        knn_im2text, sim_im2text = search_faiss(
            class_features.cpu().numpy(), unclass_features.cpu().numpy(), k=k_im2text
        )  # image2text search

        knn, sim = combine_separate_knns(
            knn_im2im,
            sim_im2im,
            knn_im2text,
            sim_im2text,
            num_classes,
        )
        knn, sim = torch.tensor(knn, device=device), torch.tensor(sim, device=device)

    # 为文本创建占位符矩阵，初始化为-1
    knn_text = -1 * torch.ones((num_classes, knn.shape[1]), dtype=knn.dtype, device=device)
    # 为文本的相似度分数创建零矩阵
    sim_text = torch.zeros((num_classes, sim.shape[1]), dtype=sim.dtype, device=device)
    # 将文本占位符和图像结果合并
    knn = torch.cat((knn_text, knn), dim=0)
    sim = torch.cat((sim_text, sim), dim=0)

    return knn, sim  # knn=(n_nodes, k)  sim=(n_nodes, k)  n_nodes=2*text_features.shape[0]


def normalize_connection_graph(G):
    """
    标准化连接图，用 PyTorch 进行计算。
    """
    # W = SparseTensor.from_dense(G)  # 将邻接矩阵转换为稀疏张量
    W = G
    # W = W - torch.diag(torch.diagonal(W))  # 去除自环
    # 获取稀疏矩阵的行、列索引和值
    row, col, value = W.coo()
    # 去除自环（即行索引与列索引相同的元素）
    mask = row != col
    row, col, value = row[mask], col[mask], value[mask]
    # 创建一个新的稀疏矩阵，去除自环后的邻接矩阵
    W_no_self_loops = SparseTensor(row=row, col=col, value=value, sparse_sizes=(W.size(0), W.size(1)))
    S = W_no_self_loops.sum(dim=1)  # 对每行进行求和，得到度
    # S = torch.sum(W_no_self_loops, dim=1)
    S[S == 0] = 1
    D = 1.0 / torch.sqrt(S)
    D[torch.isnan(D)] = 0
    D[torch.isinf(D)] = 0
    D_mh = torch.diag(D)
    # 将稀疏矩阵 W_no_self_loops 转换为稠密矩阵
    W_dense = W_no_self_loops.to_dense()
    Wn = D_mh @ W_dense @ D_mh  # 拉普拉斯矩阵
    return Wn


def knn2laplacian(knn, s, alpha=0.5):
    """
    将 k 近邻图转换为拉普拉斯矩阵，使用 PyTorch
    """
    N = knn.shape[0]  # 图的总节点数
    k = knn.shape[1]  # 设置的k近邻数

    row_idx = torch.arange(N)
    row_idx_rep = row_idx.repeat(k, 1).T.to(knn.device)
    knn_flat = knn.flatten(1)
    row_idx_rep_flat = row_idx_rep.flatten(1)
    sim_flat = s.flatten(1)
    valid_knn = knn_flat != -1
    knn_flat = knn_flat[valid_knn]
    row_idx_rep_flat = row_idx_rep_flat[valid_knn]
    sim_flat = sim_flat[valid_knn]

    # 创建稀疏矩阵
    W = SparseTensor(
        row=row_idx_rep_flat, col=knn_flat, value=sim_flat, sparse_sizes=(N, N)
    )
    # W = W + W.T  # 对称化
    # W = W + W.transpose(0, 1)
    W = W.to_symmetric()
    Wn = normalize_connection_graph(W)
    L = torch.eye(Wn.shape[0]).to(Wn.device) - alpha * Wn
    return L


def dfs_search(L, Y, tol=1e-6, maxiter=50, cast_to_numpy=True):
    out = torch.linalg.solve(L, Y)
    return out


def do_transductive_lp(unclass_features, class_features, unclass_k, class_k, gamma, alpha, scale_sim=False):
    N = class_features.shape[0]
    knn, sim = create_separate_graph(unclass_features, class_features, unclass_k, class_k)

    if scale_sim:
        xmin = torch.min(sim[knn != -1])
        xmax = torch.max(sim[knn != -1])
        sim = (sim - xmin) / (xmax - xmin)
    sim[sim < 0] = 0

    mask_knn = knn < N  # 标记k近邻节点中的文本节点
    sim[mask_knn] = sim[mask_knn] ** gamma  # 每个元素乘以其自身 gamma 次方
    L = knn2laplacian(knn, sim, alpha)

    scores = torch.zeros((unclass_features.shape[0], N), device=unclass_features.device)  # [num_unclass, num_classes]

    for idx in range(N):
        Y = torch.zeros(L.shape[0], device=unclass_features.device)
        Y[idx] = 1
        # Y[idx + N] = 1
        out = dfs_search(L, Y, cast_to_numpy=False)  # [2N, ]
        scores[:, idx] = out[N:]  # [num_unclass,]  是一个标签向量Y经过拉普拉斯矩阵L之后的结果向量

    return scores
