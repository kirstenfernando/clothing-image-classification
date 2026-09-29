
import torch
from torch import nn


class Classifier(nn.Module):
    def __init__(self, lr=1e-3, optimizer='adam', weight_decay=0.0):
        super().__init__()

        self.lr = lr
        self.optimizer_name = optimizer
        self.weight_decay = weight_decay
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, X):
        return self.net(X)

    def loss(self, outputs, y):
        return self.loss_fn(outputs, y)

    def configure_optimizers(self):
        parameters = filter(
            lambda p: p.requires_grad,
            self.parameters()
        )

        if self.optimizer_name == 'sgd':
            return torch.optim.SGD(
                parameters,
                lr=self.lr,
                momentum=0.9,
                weight_decay=self.weight_decay
            )

        return torch.optim.Adam(
            parameters,
            lr=self.lr,
            weight_decay=self.weight_decay
        )


class MLP(Classifier):
    def __init__(self, input_size, hidden_sizes, num_classes=8,
                 dropout=0.0, lr=1e-3, optimizer='adam',
                 weight_decay=0.0):

        super().__init__(
            lr=lr,
            optimizer=optimizer,
            weight_decay=weight_decay
        )

        layers = [nn.Flatten()]
        prev = input_size

        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

            prev = h

        # Final layer produces one score for each clothing class
        layers.append(nn.Linear(prev, num_classes))

        self.net = nn.Sequential(*layers)
