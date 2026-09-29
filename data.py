
import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class ClothingData:
    def __init__(self, root, img_size=224, batch_size=32,
                 mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
                 augment=True):

        self.root = root
        self.img_size = img_size
        self.batch_size = batch_size
        self.mean = mean
        self.std = std
        self.augment = augment

        # Transformations for training images
        train_transforms = [
            transforms.Resize((self.img_size, self.img_size))
        ]

        # Data augmentation is only applied to training images
        if self.augment:
            train_transforms.append(
                transforms.RandomHorizontalFlip()
            )

        train_transforms.extend([
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std)
        ])

        self.train_tf = transforms.Compose(train_transforms)

        # Validation and test images are not augmented
        self.eval_tf = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std)
        ])

        # Load the three datasets
        self.train_set = datasets.ImageFolder(
            os.path.join(self.root, 'train'),
            transform=self.train_tf
        )

        self.val_set = datasets.ImageFolder(
            os.path.join(self.root, 'valid'),
            transform=self.eval_tf
        )

        self.test_set = datasets.ImageFolder(
            os.path.join(self.root, 'test'),
            transform=self.eval_tf
        )

        # Store the class names
        self.classes = self.train_set.classes

    def train_dataloader(self):
      return DataLoader(
          self.train_set,
          batch_size=self.batch_size,
          shuffle=True,
          num_workers=2
      )

    def val_dataloader(self):
      return DataLoader(
          self.val_set,
          batch_size=self.batch_size,
          shuffle=False,
          num_workers=2
      )

    def test_dataloader(self):
      return DataLoader(
          self.test_set,
          batch_size=self.batch_size,
          shuffle=False,
          num_workers=2
      )
