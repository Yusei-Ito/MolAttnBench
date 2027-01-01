from models.utils import PositionEncoding, cosine_cutoff


class CosineCutoffPositionEncoding(PositionEncoding):
    def __init__(self, cutoff):
        super().__init__()
        self.cutoff = cutoff

    def forward(self, dist, edge_index=None, query=None, key=None, **kwargs):
        return cosine_cutoff(dist, self.cutoff).unsqueeze(-1)


SCALAR_ENCODINGS = {
    "cosine": CosineCutoffPositionEncoding,
}
