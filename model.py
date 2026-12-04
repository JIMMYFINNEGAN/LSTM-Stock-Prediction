
import torch
import torch.nn as nn

INPUT_SIZE = 5
HIDDEN_SIZE = 25
NUM_LAYERS = 1
DROPOUT = 0.1
NUM_CLASSES = 2


class StockLSTM(nn.Module):

    def __init__(
        self,
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        num_classes=NUM_CLASSES
    ):

        super().__init__()

        # LSTM recurrent layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # Fully connected classification layer
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):

        # Process the 60-day sequence
        output, (hidden, cell) = self.lstm(x)

        # Retrieve the final hidden state
        x = hidden[-1]

        # Apply dropout
        x = self.dropout(x)

        # Generate classification logits
        x = self.fc(x)

        return x


if __name__ == "__main__":

    model = StockLSTM()

    print("MODEL ARCHITECTURE")
    print(model)

    # Count trainable parameters
    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"\nTrainable parameters: {total_params:,}")

    # Generate a simulated batch
    X = torch.randn(1024, 60, 5)

    # Test forward pass
    output = model(X)

    print("\nMODEL VERIFICATION")
    print("Input shape:", X.shape)
    print("Output shape:", output.shape)
    print("All outputs finite:", torch.isfinite(output).all().item())

    print("\nModel verification complete.")
