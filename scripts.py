from data_utils import *
from model import *
from torch.optim import Optimizer, AdamW
from torch import no_grad, inf, save, cuda
import os

train_loader, test_loader, train_dataset, test_dataset = get_data()

train_labels_all = []
for _, labels in train_loader:
    train_labels_all.extend(labels.tolist())
print(f"Train labels range: {min(train_labels_all)} - {max(train_labels_all)}")

val_labels_all = []
for _, labels in test_loader:
    val_labels_all.extend(labels.tolist())
print(f"Val labels range: {min(val_labels_all)} - {max(val_labels_all)}")

def train_one_epoch(epoch_index,
                   optimizer: Optimizer,
                   criterion: nn.Module,
                   model: nn.Module,
                   dataloader: DataLoader,
                   device: str):
    running_loss = 0.0
    num_batches = len(dataloader)

    model.train()  # Убедимся, что модель в режиме обучения

    for batch_index, data in enumerate(dataloader):
        # Извлечение батча
        inputs, labels = data
        inputs = inputs.to(device)
        labels = labels.to(device)

        # Обнуление градиентов
        optimizer.zero_grad()

        # Прямое распространение
        outputs = model(inputs)

        # Подсчёт ошибки
        loss = criterion(outputs, labels)

        # Обратное распространение
        loss.backward()

        # Обновление весов
        optimizer.step()

        # Накопление потери
        running_loss += loss.item()

        # Логирование каждые 10 батчей
        if batch_index % 2 == 0:
            avg_batch_loss = running_loss / (batch_index + 1)
            print(f'Эпоха: {epoch_index}, батч: {batch_index}, средняя ошибка: {avg_batch_loss:.4f}')

    # Возвращаем среднюю потерю за эпоху
    avg_loss = running_loss / num_batches
    return avg_loss


def validate_one_epoch(model: nn.Module,
                   criterion: nn.Module,
                   dataloader: DataLoader,
                   device: str):
    running_vloss = 0.0
    num_batches = len(dataloader)

    model.eval()
    with no_grad():
        for i, vdata in enumerate(dataloader):
            vinputs, vlabels = vdata
            vinputs = vinputs.to(device)
            vlabels = vlabels.to(device)

            # Проверка на NaN/inf в данных
            if torch.isnan(vinputs).any() or torch.isinf(vinputs).any():
                print(f"WARNING: NaN/inf в входных данных батча {i}")
            if torch.isnan(vlabels).any() or torch.isinf(vlabels).any():
                print(f"WARNING: NaN/inf в метках батча {i}")

            voutputs = model(vinputs)

            # Проверка выходов модели
            if torch.isnan(voutputs).any():
                print(f"NaN в выходах модели на батче {i}")
            elif torch.isinf(voutputs).any():
                print(f"Inf в выходах модели на батче {i}")

            vloss = criterion(voutputs, vlabels)
            running_vloss += vloss.item()
            if i % 2 == 0:
                avg_batch_vloss = running_vloss / (i + 1)
                print(f'Валидация, батч: {i}, средняя ошибка: {avg_batch_vloss:.4f}')
    avg_vloss = running_vloss / num_batches
    return avg_vloss


# Инициализация
optimizer = AdamW(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()
EPOCHS = 100
best_vloss = -inf
device = 'cuda' if cuda.is_available() else 'cpu'
model.to(device)

# Создаём папку для сохранения моделей
os.makedirs('outputs', exist_ok=True)

for epoch in range(EPOCHS):
    print(f'\n=== Эпоха {epoch + 1}/{EPOCHS} ===')

    # Обучение
    avg_loss = train_one_epoch(
        epoch,
        optimizer,
        criterion,
        model,
        train_loader,
        device
    )

    # Валидация
    avg_vloss = validate_one_epoch(model, criterion, test_loader, device)

    # Сохранение лучшей модели
    if avg_vloss < best_vloss:
        best_vloss = avg_vloss
        model_path = f'outputs/drugs_best.pt'
        save(model.state_dict(), model_path)
        print(f'Модель сохранена как {model_path}, val loss: {best_vloss:.4f}')

    # Финальное логирование
    print(f'Результаты эпохи {epoch + 1}:')
    print(f'  Train loss: {avg_loss:.4f}')
    print(f'  Val loss: {avg_vloss:.4f}')
    print(f'  Лучший val loss: {best_vloss:.4f}')
