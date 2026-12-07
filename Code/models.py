
import torch
from torch import nn
from torchvision import models as tv_models


class Classifier(nn.Module):
    """
    Base class for the three models.

    Holds the cross-entropy loss and the optimizer settings so the Trainer can
    train any subclass. Subclasses build the network and store it in self.net.
    """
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
        """
        Return SGD (momentum 0.9) or Adam over the trainable parameters only.
        """
        # Only pass trainable parameters (frozen layers are skipped)
        parameters = filter(lambda p: p.requires_grad, self.parameters())

        if self.optimizer_name == 'sgd':
            return torch.optim.SGD(
                parameters,
                lr=self.lr,
                momentum=0.9,
                weight_decay=self.weight_decay
            )

        return torch.optim.Adam(parameters, lr=self.lr, weight_decay=self.weight_decay)


class MLP(Classifier):
    """
    Fully connected network.

    The image is flattened, then passed through Linear + ReLU + Dropout for each
    size in hidden_sizes, and a final Linear layer gives num_classes logits.
    """
    def __init__(
        self,
        input_size,
        hidden_sizes,
        num_classes=8,
        dropout=0.0,
        lr=1e-3,
        optimizer='adam',
        weight_decay=0.0
    ):
        super().__init__(lr=lr, optimizer=optimizer, weight_decay=weight_decay)
        self.dropout = dropout

        layers = [nn.Flatten()]
        prev = input_size

        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h

        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)


def vgg_block(num_convs, in_channels, out_channels):
    """
    One VGG block: num_convs 3x3 conv layers (padding 1), each followed by ReLU,
    then a 2x2 max-pool that halves the height and width.
    """
    layers = []

    for i in range(num_convs):
        conv_in = in_channels if i == 0 else out_channels
        layers.append(nn.Conv2d(conv_in, out_channels, kernel_size=3, padding=1))
        layers.append(nn.ReLU())

    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)


class VGG16(Classifier):
    """
    VGG16 built from scratch: five VGG blocks (13 conv layers) followed by three
    fully connected layers.

    img_size sets the input size of the first fully connected layer, since the
    five max-pools reduce the image to (img_size // 32) x (img_size // 32).
    """
    def __init__(
        self,
        num_classes=8,
        dropout=0.5,
        lr=1e-4,
        optimizer='adam',
        weight_decay=0.0,
        img_size=224
    ):
        super().__init__(lr=lr, optimizer=optimizer, weight_decay=weight_decay)
        self.dropout = dropout

        # (number of conv layers, output channels) for each block
        arch = ((2, 64), (2, 128), (3, 256), (3, 512), (3, 512))

        blocks = []
        in_channels = 3

        for num_convs, out_channels in arch:
            blocks.append(vgg_block(num_convs, in_channels, out_channels))
            in_channels = out_channels

        self.features = nn.Sequential(*blocks)

        # Five max-pooling layers each halve the image size
        s = img_size // 32

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * s * s, 4096),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4096, num_classes)
        )

        self.net = nn.Sequential(self.features, self.classifier)


class PretrainedVGG16(Classifier):
    """
    torchvision VGG16 with ImageNet weights and a new 8-class output layer.

    With freeze_features=True the convolutional layers are frozen and only the
    classifier is trained.
    """
    def __init__(
        self,
        num_classes=8,
        freeze_features=True,
        dropout=0.5,
        lr=1e-4,
        optimizer='adam',
        weight_decay=0.0
    ):
        super().__init__(lr=lr, optimizer=optimizer, weight_decay=weight_decay)
        self.dropout = dropout
        self.freeze_features = freeze_features

        # VGG16 with ImageNet weights
        model = tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1)

        # Freeze the convolutional layers if requested
        if freeze_features:
            for parameter in model.features.parameters():
                parameter.requires_grad = False

        model.classifier[2].p = dropout
        model.classifier[5].p = dropout

        # Replace the 1000-class ImageNet output with the 8 clothing classes
        model.classifier[6] = nn.Linear(4096, num_classes)

        self.net = model
