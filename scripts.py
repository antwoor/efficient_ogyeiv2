from data_utils import *
from model import *
from torch.optim import Optimizer, AdamW
from torch import no_grad, inf, save, cuda

train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset = get_data()

def train_one_epoch(epoch_index,
                    optimizer: Optimizer,
                    criterion: nn.Module,
                    model: nn.Module,
                    dataloader: DataLoader,
                    device: str
                    ):
    last_loss = 0.
    running_loss = 0.
    # Ваш код для обновления весов модели и расчёта ошибки 
    # за последние 20 батчей на обучающем датасете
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

        # Суммирование ошибки за последние 100 батчей
        running_loss += loss.item()
        if batch_index % 20 == 19:
            last_loss = running_loss / 20. # средняя ошибка за 100 батчей
            print(f'Эпоха: {epoch_index}, батч: {batch_index}, ошибка {last_loss}')
            running_loss = 0.
    return last_loss


optimizer = AdamW(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()
EPOCHS = 100
best_vloss = inf
device = 'cuda' if cuda.is_available() else 'cpu'
model.to(device)

for epoch in range(EPOCHS):
    print(f'Эпоха {epoch}')
    model.train()
    # Ваш код для проведения эпохи обучения
    avg_loss =train_one_epoch(epoch,
                    optimizer,
                    criterion,
                    model,
                    train_loader,
                    device)
    # и подсчёта ошибки на валидации
    model.eval()
    running_vloss = 0.0
    with no_grad():
        for i, vdata in enumerate(val_loader):
            vinputs, vlabels = vdata
            vinputs = vinputs.to(device)
            vlabels = vlabels.to(device)
            voutputs = model(vinputs)
            vloss = criterion(voutputs, vlabels)
            running_vloss += vloss
        
    avg_vloss = running_vloss / (len(val_loader) + 1)
    
    # ВАШ КОД ДЛЯ СОХРАНЕНИЯ ЛУЧШЕЙ МОДЕЛИ
    # Сохранение лучшей модели
    if avg_vloss < best_vloss:
        best_vloss = avg_vloss
        model_path = f'outputs/colour_vetements_{epoch}.pt'
        save(model.state_dict(), model_path)

    print(f'В конце эпохи ошибка train {avg_loss}, ошибка val {avg_loss}') 
    print(f'В конце эпохи ошибка train {avg_loss}, ошибка val {avg_vloss}') 