import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.transforms import Compose, Resize, ToTensor, Normalize, RandomHorizontalFlip, RandomVerticalFlip, RandomRotation, ColorJitter

mean = [0.485, 0.456, 0.406] # ImageNet stats
std = [0.229, 0.224, 0.225]
im_size = 224
b_s = 32
test_p = "./archive/ogyeiv2/ogyeiv2/test"
train_p = "./archive/ogyeiv2/ogyeiv2/train"
val_p = "./archive/ogyeiv2/ogyeiv2/valid"
num_w = 2

train_transform = Compose([
    Resize((im_size, im_size)),
    ToTensor(),
    Normalize(mean=mean, std=std),
    RandomHorizontalFlip(p=0.2),
    RandomVerticalFlip(p=0.2),
    RandomRotation([-5, 5], fill=255),
    ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2)
])

test_transform = Compose([
    Resize((im_size, im_size)),
    ToTensor(),
    Normalize(mean=mean, std=std)
])

class DrugDataset(ImageFolder):
     def __init__(self, root, transform=None):
        super().__init__(root=root, transform=transform)


def get_data(train_path=train_p, test_path=test_p, val_path=val_p,
                    batch_size=b_s, num_workers=num_w):
    #классы обёртки для датасетов
    train_dataset = DrugDataset(train_path, transform=train_transform)
    test_dataset = DrugDataset(test_path, transform=test_transform)
    val_dataset = DrugDataset(val_path, transform=test_transform)
    #классы-обёртки над датасетами (даталоадеры)
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset

if __name__ == '__main__':
    dataset = DrugDataset(root='ogyeiv2/train')
    print(dataset.classes)
    i=120
    img, label = dataset[i]
    print(f"{label} - имя класса {dataset.classes[label]}")
