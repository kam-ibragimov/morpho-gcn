import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv


class PhiPerCandidate(nn.Module):
    """Element-wise embedder: R^D -> R^E (applied row-wise).
       R - is the number of candidate descriptors per measurment (Monte carlo generator)
       E - embedding dimension
    """

    def __init__(self, embed_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None: hidden_dim = embed_dim
        self.net = nn.Sequential(
            nn.LazyLinear(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim), nn.ReLU()
        )

    def forward(self, x):  # x: [K_i, D_i]
        return self.net(x)  # [K_i, E]


class CandContextFuse(nn.Module):
    """
        This guy is needed to kinda inject the context from the graph into each candidate emebdding
        Fusion block: [K,E] + context[E] -> [K,E] (residual).
    """

    def __init__(self, E, hidden_dim=None):
        super().__init__()
        if hidden_dim is None: hidden_dim = E
        self.net = nn.Sequential(
            nn.Linear(2 * E, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, E)
        )

    def forward(self, H, ctx):  # H:[K,E], ctx:[E]
        K = H.size(0)
        ctx_t = ctx.unsqueeze(0).expand(K, -1)  # [K,E]
        upd = self.net(torch.cat([H, ctx_t], dim=1))
        return H + upd  # residual, [K,E]


class MorphoGCN(nn.Module):

    def __init__(self,
                 num_nodes,  # X (number of measurement nodes)
                 embed_dim,  # E
                 connection_matrix,  # [X, X]
                 L=2,  # number of GNN layers
                 pool="mean",  # set pooling for context
                 edge_threshold=0.0,
                 use_edge_weights=True,
                 add_self_loops=True):
        super().__init__()
        self.X = len(num_nodes)
        self.E = embed_dim
        self.L = int(L)
        self.pool = pool
        self.use_edge_weights = use_edge_weights

        # Per-node row-wise embedders φ_i: [K_i, D_i] -> [K_i, E] (D_i inferred lazily)
        self.phi = nn.ModuleList([PhiPerCandidate(embed_dim) for _ in range(self.X)])

        # Graph from connection matrix
        edge_index, edge_weight = self._cmat_to_edge(connection_matrix, edge_threshold, add_self_loops)
        self.register_buffer("edge_index", edge_index)  # [2, Eedges]
        self.register_buffer("edge_weight", edge_weight)  # [Eedges]

        # GCN layers over node contexts (size E)
        self.gcn = nn.ModuleList([GCNConv(self.E, self.E, add_self_loops=False) for _ in range(self.L)])

        # Fuse graph-refined context back into candidates at each layer
        self.fuse = nn.ModuleList([nn.ModuleList([CandContextFuse(self.E) for _ in range(self.X)])
                                   for _ in range(self.L)])

        # Final candidate scorers g_i: [K_i, E] -> [K_i, 1] (row-wise)
        self.scorer = nn.ModuleList([
            nn.Sequential(nn.Linear(self.E, self.E), nn.ReLU(), nn.Linear(self.E, 1))
            for _ in range(self.X)
        ])

    @staticmethod
    def _cmat_to_edge(connection_matrix, threshold=0.0, add_self_loops=True):
        cm = connection_matrix.detach().cpu().numpy() if isinstance(connection_matrix, torch.Tensor) \
            else np.asarray(connection_matrix, dtype=float)
        N = cm.shape[0]
        assert cm.shape == (N, N)
        mask = cm >= float(threshold)
        if not add_self_loops:
            np.fill_diagonal(mask, False)
        src, dst = np.nonzero(mask)
        edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)
        edge_weight = torch.tensor(cm[src, dst], dtype=torch.float)
        return edge_index, edge_weight

    def _pool_ctx(self, H_list):
        ctxs = []
        for H in H_list:
            if self.pool == "mean":
                ctxs.append(H.mean(dim=0))
            elif self.pool == "max":
                ctxs.append(H.max(dim=0).values)
            else:
                raise ValueError("Unsupported pool mode")
        return torch.stack(ctxs, dim=0)  # [X, E]

    def forward(self, raw_features, noisy_metrics_list):
        """
        raw_features: list of length X; item i is float tensor [K_i, D_i] (D_i can differ per i)
        noisy_metrics_list: list of length X; item i is float tensor [K_i] (candidate metric values)
        """
        assert len(raw_features) == self.X and len(noisy_metrics_list) == self.X

        # Initial per-candidate embeddings (keeps [K_i, E] and adapts to D_i lazily)
        H = [self.phi[i](raw_features[i]) for i in range(self.X)]  # list of [K_i, E]

        # L layers: pool -> GCN -> fuse back (candidates evolve each layer)
        for l in range(self.L):
            C = self._pool_ctx(H)  # [X, E]
            if self.use_edge_weights:
                C = self.gcn[l](C, self.edge_index, self.edge_weight)
            else:
                C = self.gcn[l](C, self.edge_index)
            C = F.relu(C)
            H = [self.fuse[l][i](H[i], C[i]) for i in range(self.X)]  # list of [K_i, E]

        # Final candidate scoring and convex combination (per node)
        preds = []
        for i in range(self.X):
            logits = self.scorer[i](H[i]).squeeze(-1)  # [K_i]
            weights = torch.softmax(logits, dim=0)  # [K_i]
            if weights.device != noisy_metrics_list[i].device:
                weights = weights.to(noisy_metrics_list[i].device)
            preds.append(torch.sum(weights * noisy_metrics_list[i]))  # scalar
        return torch.stack(preds, dim=0)  # [X]


class MorphoGNNData(Data):

    def __init__(self, raw_features, edge_index, noisy_metrics_list, y):
        super().__init__()
        self.raw_features = raw_features
        self.edge_index = edge_index
        self.noisy_metrics_list = noisy_metrics_list
        self.y = y