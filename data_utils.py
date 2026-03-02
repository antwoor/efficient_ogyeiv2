import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.transforms import Compose, Resize, ToTensor, Normalize, RandomHorizontalFlip, RandomVerticalFlip, RandomRotation, ColorJitter

MEAN = [0.485, 0.456, 0.406] # ImageNet stats
STD = [0.229, 0.224, 0.225]

IMAGE_SIZE = 224
BATCH_SIZE = 256
TEST_PATH = "ogyeiv2/test"
TRAIN_PATH = "ogyeiv2/train"
NUM_WORKERS = 2

train_transform = Compose([
    Resize((IMAGE_SIZE, IMAGE_SIZE)),
    ToTensor(),
    RandomHorizontalFlip(p=0.2),
    RandomVerticalFlip(p=0.2),
    RandomRotation([-5, 5], fill=0),  # 0 — в нормализованном пространстве; fill=255 портил BatchNorm
    ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2),
    Normalize(mean=MEAN, std=STD),
])

test_transform = Compose([
    Resize((IMAGE_SIZE, IMAGE_SIZE)),
    ToTensor(),
    Normalize(mean=MEAN, std=STD)
])

class DrugDataset(ImageFolder):
     def __init__(self, root, transform=None):
        super().__init__(root=root, transform=transform)


def get_data(train_path=TRAIN_PATH, test_path=TEST_PATH,
                    batch_size=BATCH_SIZE, num_workers=8):
    #классы обёртки для датасетов
    train_dataset = DrugDataset(train_path, transform=train_transform)
    test_dataset = DrugDataset(test_path, transform=test_transform)
    #классы-обёртки над датасетами (даталоадеры)
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)
    return train_loader, test_loader, train_dataset, test_dataset

if __name__ == '__main__':
    dataset = DrugDataset(root='ogyeiv2/train')
    print(dataset.classes)
    i=120
    img, label = dataset[i]
    print(f"{label} - имя класса {dataset.classes[label]}")
