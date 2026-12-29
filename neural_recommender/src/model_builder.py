from torch import nn

class MatrixFactorization(nn.Module):
    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 80):
        super().__init__()
        self.P = nn.Embedding(
            num_embeddings=num_users,
            embedding_dim=embedding_dim
        )
        self.Q = nn.Embedding(
            num_embeddings=num_items,
            embedding_dim=embedding_dim
        )
        self.user_bias = nn.Embedding(
            num_embeddings=num_users,
            embedding_dim=1
        )
        self.item_bias = nn.Embedding(
            num_embeddings=num_items,
            embedding_dim=1
        )
        nn.init.normal_(self.P.weight, std=0.01)
        nn.init.normal_(self.Q.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_id: str, item_id: str):
        P_u = self.P(user_id)
        Q_i = self.Q(item_id)
        b_u = self.user_bias(user_id)
        b_i = self.item_bias(item_id)

        outputs = (P_u * Q_i).sum() + b_u.squeeze() + b_i.squeeze()
        return outputs.flatten()

MODEL_DISPATCHER = {
    "matrix_factorization": MatrixFactorization
}