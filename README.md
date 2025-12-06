构建一个使用PyTorch框架的轴承故障诊断模型。这个模型将结合VMD（变分模态分解）、CNN（卷积神经网络）、BiGRU（双向门控循环单元）以及注意力机制（Attention），以实现对轴承故障的准确诊断。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/65dd20b43caa4e3586fa84123fe9c8f0.png)


轴承故障诊断创新全代码。
pytorch框架可作为故障诊断入门

我们可以构建一个使用PyTorch框架的轴承故障诊断模型。这个模型将结合VMD（变分模态分解）、CNN（卷积神经网络）、BiGRU（双向门控循环单元）以及注意力机制（Attention），以实现对轴承故障的准确诊断。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/88ff5342159c485d80a34c7eaaf75d93.png)


### 1. 数据准备

首先，我们需要加载并预处理数据。假设你已经有了经过VMD处理的数据，并且已经将其保存为`.mat`文件。

#### `data_loader.py`
```python
import torch
from joblib import dump, load
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

def dataloader(batch_size=32, workers=2):
    # 加载训练集
    train_xdata = load('vmd_trainX_1024_10c.mat')
    train_ylabel = load('vmd_trainY_1024_10c.mat')
    
    # 加载验证集
    val_xdata = load('vmd_valX_1024_10c.mat')
    val_ylabel = load('vmd_valY_1024_10c.mat')
    
    # 加载测试集
    test_xdata = load('vmd_testX_1024_10c.mat')
    test_ylabel = load('vmd_testY_1024_10c.mat')

    # 创建DataLoader
    train_dataset = TensorDataset(torch.tensor(train_xdata), torch.tensor(train_ylabel))
    val_dataset = TensorDataset(torch.tensor(val_xdata), torch.tensor(val_ylabel))
    test_dataset = TensorDataset(torch.tensor(test_xdata), torch.tensor(test_ylabel))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=workers)

    return train_loader, val_loader, test_loader
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8aeb74169ba64724825a3b21eb613086.png)

### 2. 模型定义

接下来，我们定义包含CNN、BiGRU和注意力机制的模型。

#### `model.py`
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN_BiGRU_Attention(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2):
        super(CNN_BiGRU_Attention, self).__init__()
        
        # CNN layers
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        
        # BiGRU layers
        self.bigru = nn.GRU(128, hidden_dim, num_layers=num_layers, bidirectional=True, batch_first=True)
        
        # Attention mechanism
        self.attention_weights = nn.Parameter(torch.Tensor(hidden_dim * 2, 1))
        nn.init.xavier_uniform_(self.attention_weights)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        
    def forward(self, x):
        # CNN part
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        
        # Flatten for GRU input
        x = x.permute(0, 2, 1)
        
        # BiGRU part
        x, _ = self.bigru(x)
        
        # Attention mechanism
        attention_weights = torch.tanh(x).matmul(self.attention_weights)
        attention_weights = F.softmax(attention_weights, dim=1)
        x = x.mul(attention_weights).sum(dim=1)
        
        # Output layer
        x = self.fc(x)
        
        return x
```

### 3. 训练脚本

编写训练脚本来训练模型。

#### `train.py`
```python
import torch
import torch.optim as optim
from model import CNN_BiGRU_Attention
from data_loader import dataloader

def train_model(model, train_loader, val_loader, epochs=100, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader)}")
        
        # Validation phase
        model.eval()
        with torch.no_grad():
            correct = 0
            total = 0
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            print(f"Validation Accuracy: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    batch_size = 32
    train_loader, val_loader, _ = dataloader(batch_size=batch_size)
    
    model = CNN_BiGRU_Attention(input_dim=1024, hidden_dim=128, output_dim=10)
    train_model(model, train_loader, val_loader)
```

### 4. 测试脚本

编写测试脚本来评估模型性能。

#### `test.py`
```python
import torch
from model import CNN_BiGRU_Attention
from data_loader import dataloader

def test_model(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        print(f"Test Accuracy: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    batch_size = 32
    _, _, test_loader = dataloader(batch_size=batch_size)
    
    model = CNN_BiGRU_Attention(input_dim=1024, hidden_dim=128, output_dim=10)
    model.load_state_dict(torch.load('best_model_vmd_cnn_bigru_att.pt'))  # Load the best model
    test_model(model, test_loader)
```

### 5. 运行步骤

1. **安装依赖**：
   ```bash
   pip install torch joblib
   ```

2. **运行训练脚本**：
   ```bash
   python train.py
   ```

3. **运行测试脚本**：
   ```bash
   python test.py
   ```

根据你提供的代码片段和图片，我们可以继续完善模型的定义，并提供完整的训练脚本。以下是完整的模型定义和训练脚本。

### 模型定义

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class VMD_CNN_BiGRU_Attention(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2):
        super(VMD_CNN_BiGRU_Attention, self).__init__()
        
        # CNN layers
        self.conv1 = nn.Conv1d(input_dim, 32, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        # BiGRU layers
        self.bigru = nn.GRU(128, hidden_dim, num_layers=num_layers, bidirectional=True, batch_first=True)
        
        # Attention mechanism
        self.attention_weights = nn.Parameter(torch.Tensor(hidden_dim * 2, 1))
        nn.init.xavier_uniform_(self.attention_weights)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        
    def forward(self, x):
        # CNN part
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = F.relu(self.conv3(x))
        x = self.pool3(x)
        
        # Flatten for GRU input
        x = x.permute(0, 2, 1)
        
        # BiGRU part
        x, _ = self.bigru(x)
        
        # Attention mechanism
        attention_weights = torch.tanh(x).matmul(self.attention_weights)
        attention_weights = F.softmax(attention_weights, dim=1)
        x = x.mul(attention_weights).sum(dim=1)
        
        # Output layer
        x = self.fc(x)
        
        return x
```

### 数据加载器

```python
import torch
from joblib import dump, load
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

def dataloader(batch_size=32, workers=2):
    # 加载训练集
    train_xdata = load('vmd_trainX_1024_10c.mat')
    train_ylabel = load('vmd_trainY_1024_10c.mat')
    
    # 加载验证集
    val_xdata = load('vmd_valX_1024_10c.mat')
    val_ylabel = load('vmd_valY_1024_10c.mat')
    
    # 加载测试集
    test_xdata = load('vmd_testX_1024_10c.mat')
    test_ylabel = load('vmd_testY_1024_10c.mat')

    # 创建DataLoader
    train_dataset = TensorDataset(torch.tensor(train_xdata), torch.tensor(train_ylabel))
    val_dataset = TensorDataset(torch.tensor(val_xdata), torch.tensor(val_ylabel))
    test_dataset = TensorDataset(torch.tensor(test_xdata), torch.tensor(test_ylabel))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=workers)

    return train_loader, val_loader, test_loader
```

### 训练脚本

```python
import torch
import torch.optim as optim
from model import VMD_CNN_BiGRU_Attention
from data_loader import dataloader

def train_model(model, train_loader, val_loader, epochs=100, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader)}")
        
        # Validation phase
        model.eval()
        with torch.no_grad():
            correct = 0
            total = 0
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            print(f"Validation Accuracy: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    batch_size = 32
    train_loader, val_loader, _ = dataloader(batch_size=batch_size)
    
    model = VMD_CNN_BiGRU_Attention(input_dim=1024, hidden_dim=128, output_dim=10)
    train_model(model, train_loader, val_loader)
```

### 测试脚本

```python
import torch
from model import VMD_CNN_BiGRU_Attention
from data_loader import dataloader

def test_model(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        print(f"Test Accuracy: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    batch_size = 32
    _, _, test_loader = dataloader(batch_size=batch_size)
    
    model = VMD_CNN_BiGRU_Attention(input_dim=1024, hidden_dim=128, output_dim=10)
    model.load_state_dict(torch.load('best_model_vmd_cnn_bigru_att.pt'))  # Load the best model
    test_model(model, test_loader)
```

### 运行步骤

1. **安装依赖**：
   ```bash
   pip install torch joblib
   ```

2. **运行训练脚本**：
   ```bash
   python train.py
   ```

3. **运行测试脚本**：
   ```bash
   python test.py
   ```

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ea15c16231d54b5a9cd8a0baf591a831.png)


Here is the continuation of the code based on the context:

```python
from sklearn.metrics import confusion_matrix
import torch.nn.functional as F

# 模型训练与验证
def train_and_validate(model, train_loader, val_loader, epochs=50, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        train_loss = running_loss / len(train_loader)
        train_accuracy = 100 * correct / total
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)
        
        # Validation phase
        model.eval()
        with torch.no_grad():
            running_loss = 0.0
            correct = 0
            total = 0
            
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            val_loss = running_loss / len(val_loader)
            val_accuracy = 100 * correct / total
            val_losses.append(val_loss)
            val_accuracies.append(val_accuracy)
        
        print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%")
        print(f"Epoch [{epoch+1}/{epochs}], Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.2f}%")
    
    return train_losses, train_accuracies, val_losses, val_accuracies

# 训练和验证模型
batch_size = 32
train_loader, val_loader, _ = dataloader(batch_size=batch_size)

model = VMD_CNN_BiGRU_Attention(input_dim=1024, hidden_dim=128, output_dim=10)
train_losses, train_accuracies, val_losses, val_accuracies = train_and_validate(model, train_loader, val_loader)

# 绘制训练和验证损失及准确率曲线
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.legend()
plt.title('Loss Over Epochs')

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label='Train Accuracy')
plt.plot(val_accuracies, label='Val Accuracy')
plt.legend()
plt.title('Accuracy Over Epochs')

plt.show()

# 计算混淆矩阵
model.eval()
all_predictions = []
all_labels = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        all_predictions.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

cm = confusion_matrix(all_labels, all_predictions)
print(cm)
```
继续进行轴承故障诊断模型的训练与评估，并且可能需要进一步绘制或分析一些数据。这里我将继续完成相关代码示例，以帮助您更好地理解和实现您的项目目标。

### 完整代码示例

假设我们已经完成了数据加载、模型定义以及训练脚本的编写，现在我们将继续进行模型的测试与结果可视化。

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import torch.nn.functional as F

# 假设之前已定义了train_and_validate函数并进行了模型训练

def test_model(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_predictions)
    print("Confusion Matrix:")
    print(cm)

    # 可视化预测结果
    plt.figure(figsize=(12, 6))
    
    # 绘制混淆矩阵
    plt.subplot(1, 2, 1)
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(10)  # 假设有10个类别
    plt.xticks(tick_marks, range(10))
    plt.yticks(tick_marks, range(10))
    plt.ylabel('True label')
    plt.xlabel('Predicted label')

    # 绘制某个样本的原始信号与其预测标签
    sample_index = 0  # 示例索引
    sample_data = test_loader.dataset[sample_index][0].numpy()  # 获取第一个样本的数据
    
    plt.subplot(1, 2, 2)
    plt.plot(sample_data)
    plt.title(f'Sample Prediction: {all_predictions[sample_index]}')
    
    plt.tight_layout()
    plt.show()

# 加载测试数据集
batch_size = 32
_, _, test_loader = dataloader(batch_size=batch_size)

# 加载训练好的模型权重
model = VMD_CNN_BiGRU_Attention(input_dim=1024, hidden_dim=128, output_dim=10)
model.load_state_dict(torch.load('best_model_vmd_cnn_bigru_att.pt'))  # 根据实际情况修改路径

# 测试模型并显示结果
test_model(model, test_loader)
```

这段代码实现了以下功能：

1. **测试模型**：通过`test_model`函数加载测试数据并对模型进行测试，记录所有的真实标签和预测标签。
2. **计算混淆矩阵**：使用`sklearn.metrics.confusion_matrix`来计算混淆矩阵，用于评估模型在每个类别的分类准确性。
3. **结果可视化**：
   - 绘制混淆矩阵，直观地展示模型在各个类别上的表现。
   - 展示一个特定样本的原始信号及其对应的预测标签，以便更直接地观察模型的预测效果。

请确保按照实际的数据集路径和模型文件路径对代码中的相应部分进行修改。这段代码应该可以帮助您进一步完成轴承故障诊断项目的开发与调试。
