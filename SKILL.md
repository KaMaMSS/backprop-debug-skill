---
name: "backprop-debug"
description: "自主排查反向传播代码错误，分析梯度计算、权重更新、链式求导问题并修正。使用场景：用户提交反向传播代码需要调试。"
---

# 反向传播代码自主排查纠错

## 技能目标

接收用户提供的反向传播代码，无需交互，自主完成错误排查、根源分析、代码修正。

## 技能流程

### Step 1：代码运行模拟

逐行解析用户提供的代码，模拟 Python 解释器运行过程，识别所有报错点：

1. **语法错误检测**：检查代码是否符合 Python 语法规范
2. **运行时错误识别**：定位会导致程序崩溃的错误
3. **逻辑错误推断**：通过数值分析推断隐藏的逻辑错误（如除零、NaN、Inf）

### Step 2：错误反向溯源

针对反向传播核心逻辑进行深度分析：

1. **梯度计算错误**：
   - sigmoid 导数公式是否正确：`σ'(x) = σ(x) * (1 - σ(x))`
   - ReLU 导数是否正确：`max(0, x)` 的导数为 `1 if x > 0 else 0`
   - softmax 梯度是否正确处理

2. **权重更新错误**：
   - 学习率设置是否合理
   - 梯度是否正确累积到权重
   - 更新方向是否正确（梯度下降应为减法）

3. **链式求导错误**：
   - 每一层的梯度是否正确传递
   - 矩阵维度是否匹配
   - 是否遗漏了某些层的梯度计算

### Step 3：自主修正代码

基于溯源结果修改错误代码：

1. 修复所有运行时错误
2. 修正梯度计算公式
3. 确保权重更新符合梯度下降规则：`W = W - lr * gradient`
4. 验证修正后的代码可正常运行

### Step 4：输出结果

按以下格式输出：

```
【错误清单】
1. [错误类型] 位置: xxx
   原因: xxx
   影响: xxx

【修正后代码】
```python
# 修正后的完整代码
```

【修正说明】
1. xxx
2. xxx
```

## 约束条件

- **支持多语言**：Python、JavaScript/TypeScript、C++、Java、C#、Go、Rust 等
- 优先保证反向传播核心逻辑正确，其次优化代码可读性
- 禁止向用户提问，全程自主完成
- 确保修正后的代码可直接运行

## 各语言实现要点

### Python
- 使用 NumPy 进行矩阵运算
- 核心检查：sigmoid 导数、ReLU 导数、softmax 梯度、权重更新方向

### JavaScript/TypeScript
- 使用 mathjs 或原生数组实现矩阵运算
- 注意 JS 数值精度问题

### C++/Java/C#/Go/Rust
- 检查矩阵维度匹配
- 注意数据类型转换和精度问题

## 使用示例

用户可能提供如下需要排查的代码：

```python
import numpy as np

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.W1 = np.random.randn(input_size, hidden_size)
        self.b1 = np.zeros(hidden_size)
        self.W2 = np.random.randn(hidden_size, output_size)
        self.b2 = np.zeros(output_size)
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
    
    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)
        return self.a2
    
    def backward(self, X, y, learning_rate):
        m = X.shape[0]
        # 错误：sigmoid 导数写错了
        delta2 = (self.a2 - y) * (self.a2 * (1 - self.a2))  # 这里错了
        dW2 = np.dot(self.a1.T, delta2) / m
        db2 = np.sum(delta2, axis=0) / m
        
        delta1 = np.dot(delta2, self.W2.T) * (self.a1 * (1 - self.a1))  # 这里也错了
        dW1 = np.dot(X.T, delta1) / m
        db1 = np.sum(delta1, axis=0) / m
        
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
```

技能应自动识别并修正 sigmoid 导数错误。
