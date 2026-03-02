import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Resize, ToTensor, Normalize, RandomHorizontalFlip, RandomVerticalFlip, RandomRotation, ColorJitter
import os 
from pathlib import Path
from PIL import Image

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

class DrugDataset(Dataset):
    def __init__(self, root, transform=None):
        self.images_dir = Path(f"{root}/images/")
        self.labels_dir = Path(f"{root}/labels/")
        #print(self.labels_dir, self.images_dir)
        self.transform = transform
        self.img_dir_list = sorted(self.images_dir.glob('*.jpg'))
        self.label_dir_list = sorted(self.labels_dir.glob('*.txt'))
        if len(self.img_dir_list) != len(self.label_dir_list):
            raise ValueError(f"length of labels {len(self.label_dir_list)} and images {len(self.img_dir_list)} are not the same")
    #функция подсчёта файлов в директории
    @staticmethod
    def count_files_in_directory(directory_path):
        count = 0
        for filename in os.listdir(directory_path):
            file_path = os.path.join(directory_path, filename)
            if os.path.isfile(file_path):
                count += 1
        return count
    
    def __len__(self):
        return len(self.img_dir_list)

    def __getitem__(self, idx):
        img_path = self.img_dir_list[idx]
        
        with open(self.label_dir_list[idx], 'r') as f: 
            label = f.read().strip()
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        print(img_path, self.label_dir_list[idx], label)
        return image, label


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
    dataset = DrugDataset(train_p, transform=train_transform)
    dataset[0]