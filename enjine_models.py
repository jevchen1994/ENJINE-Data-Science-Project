"""Model architectures for the ENJINE Data Challenge."""

import torch


class MV_LSTM(torch.nn.Module):
    """Multivariate LSTM used in the experimental PyTorch section."""

    def __init__(self, n_features: int, seq_length: int) -> None:
        super().__init__()
        self.n_features = n_features
        self.seq_len = seq_length
        self.n_hidden = 10
        self.n_layers = 1

        self.l_lstm = torch.nn.LSTM(
            input_size=n_features,
            hidden_size=self.n_hidden,
            num_layers=self.n_layers,
            batch_first=True,
        )
        self.l_linear = torch.nn.Linear(self.n_hidden * self.seq_len, 1)

    def init_hidden(self, batch_size: int) -> None:
        hidden_state = torch.zeros(self.n_layers, batch_size, self.n_hidden)
        cell_state = torch.zeros(self.n_layers, batch_size, self.n_hidden)
        self.hidden = (hidden_state, cell_state)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, _ = x.size()
        lstm_out, self.hidden = self.l_lstm(x, self.hidden)
        x = lstm_out.contiguous().view(batch_size, -1)
        return self.l_linear(x)
