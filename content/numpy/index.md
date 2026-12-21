+++
title = "NumPy 简易文档：面向机器学习"
summary = "从一张答题记录表出发，用 NumPy 算分、检查预测误差，再让线性回归自己学出计分规则。附分类、文件读写和常见错误速查。"
tags = ['文档', 'AI生成文章' , 'NumPy', '机器学习']
showAuthor = false
showAuthorsBadges = false
showDate = false
showTableOfContents = true
showPagination = false
+++

答对一题加 3 分，答错一题扣 2 分，每个人还有 1 分起始分。给你一张答题记录表，算出每个人的分数并不难。

要是反过来呢？**只给答题记录和最后的分数，能不能把计分规则猜回来？**

我们先用 NumPy 算一遍分，再把规则藏起来，看看[线性回归](#regression)能学出什么。已经在写代码的话，也可以直接跳到[文件读写](#files)或[常见错误速查](#troubleshooting)。

## 数组与索引 {#arrays}

如果还没装 NumPy，先在终端里运行一次：

```sh
python -m pip install numpy
```

### 读懂数组的 shape {#shape}

先看三个人的记录。每个人可以跳过不会的题，所以答题总数不一定相同。

| 姓名 | 答对 | 答错 | 得分 |
| --- | ---: | ---: | ---: |
| 小林 | 4 | 1 | 11 |
| 小夏 | 2 | 2 | 3 |
| 小周 | 3 | 0 | 10 |

把「答对」和「答错」两列放进 `X`，把我们想预测的得分单独放进 `y`。接下来几节可以在同一个 Python 会话里顺着运行。

```python
import numpy as np

X = np.array([[4, 1],
              [2, 2],
              [3, 0]], dtype=np.float64)
y = np.array([11., 3., 10.])

print(X.shape)  # (3, 2)：3 个人，每人有 2 个数
print(X.ndim)   # 2：有两个轴
print(X.size)   # 6：元素总数
print(X.dtype)  # float64：元素类型
```

`np.array` 把列表变成了 NumPy 的多维数组 `ndarray`。这里的 `X` 有两个轴：沿着第 0 轴往下走，换了一个人；沿着第 1 轴往右走，从答对数换成了答错数。

这就是机器学习里常见的 `X.shape == (N, D)`。一行是一条**样本**，一列是一个**特征**。这里 `N = 3`，`D = 2`。

### 一列数有几种写法 {#vectors}

表里的得分明明占了一列，为什么 `y.shape` 打印出来却是 `(3,)`？看一下我们传给 `np.array` 的列表：三个数只套了一层方括号，NumPy 只看到了一个轴。

```python
print(y.shape)                 # (3,)
print(y.T.shape)               # (3,)，只有一个轴，转置后还是它自己
print(y.reshape(1, -1).shape)  # (1, 3)，一行三列
print(y.reshape(-1, 1).shape)  # (3, 1)，三行一列
```

`reshape(-1, 1)` 可以读成「每行放一个数，行数你帮我算」。元素总数固定，所以一次只能留一个 `-1`。先记住 `(3,)` 和 `(3, 1)` 的区别，等算误差时就能看到它有多重要。

**需要从零创建数组时**，可以按用途挑一个函数：

```python
zeros = np.zeros((2, 3))             # 全 0，默认浮点数
ones = np.ones((2, 3), dtype=np.float32)
filled = np.full((2, 3), 0.5)        # 填入指定值
same_shape = np.zeros_like(ones)     # 沿用形状和 dtype
ids = np.arange(5)                  # [0, 1, 2, 3, 4]，不含终点
grid = np.linspace(0, 1, 5)          # [0, 0.25, 0.5, 0.75, 1]，默认含终点
identity = np.eye(3)                # 3 × 3 单位矩阵
```

答对的题数明明是整数，为什么一开始就用 `float64`？因为后面要减去平均值，还要用小数更新权重。像 `W -= 0.05 * dW` 这样的写法会把结果写回原数组，整数数组装不下浮点结果。已有的数组可以用 `W = W.astype(np.float64)` 转换。数据量大时，`float32` 只占一半空间；类别编号则通常用整数。

### 选行、选列和筛选 {#indexing}

想知道小林答错了几题，先找到小林这一行，再看「答错」这一列。写成代码也是这个顺序：`X[行, 列]`，下标从 0 开始。

```python
print(X[0, 1])         # 1.0
print(X[:2])           # 小林和小夏的记录
print(X[-1])           # [3. 0.]，最后一个人
print(X[::2])          # 从第 0 行开始，隔一行取一行
print(X[[2, 0]])       # 先取小周，再取小林
print(X[:, 0])         # [4. 2. 3.]，所有人的答对数
print(X[:, 0].shape)   # (3,)
print(X[:, :1].shape)  # (3, 1)
```

最后两行取到的数完全相同。区别在于 `0` 指定了一列，列轴就消失了；`:1` 切出了一段，哪怕只有一列，也会保留列轴。切片的写法是 `起点:终点:步长`，不包含终点。

如果想找出答对至少 3 题的人，我们事先并不知道该取哪几行。可以先让每一行回答一次「符合条件吗？」

```python
mask = X[:, 0] >= 3
print(mask)                   # [ True False  True]
print(X[mask])                # 小林和小周的两行记录
print(y[mask])                # [11. 10.]，两人的得分
print(np.where(mask, 1, 0))   # [1 0 1]，保留三个人，按条件填值
```

再加一条「一道也没答错」，就写成 `(X[:, 0] >= 3) & (X[:, 1] == 0)`。每个条件都加上括号，用 `&`、`|`、`~` 表示逐元素的与、或、非。Python 的 `and` 和 `or` 会尝试判断整个数组的真假。

**改了切片，原数组怎么也变了？**

```python
a = np.array([1., 2., 3.])
view = a[:2]             # 基本切片通常是视图，共享数据
view[0] = 99
print(a)                 # [99., 2., 3.]

independent = a[:2].copy()
independent[0] = 0       # 不影响 a
```

`a[:2]` 像是在原数组上开了一扇窗，透过它改的还是原来的数据。这叫**视图**。`b = a` 则连新窗口都没开，只是给同一个数组起了另一个名字。用 `X[[2, 0]]` 或 `X[mask]` 读出的数组是副本，`reshape` 两种情况都有可能。准备在切片上试改数据时，写上 `.copy()` 最省心。

## 从答题记录算出分数 {#operations}

### 逐元素运算与广播 {#broadcasting}

小林答对 4 题、答错 1 题。他从答对的题里拿到 12 分，又因为答错扣了 2 分。把这两笔分开记，就是 `[12, -2]`。

```python
points = np.array([3., -2.])
parts = X * points
print(parts)
# [[12. -2.]
#  [ 6. -4.]
#  [ 9. -0.]]
```

`*` 把对应位置的数相乘。可 `X` 有三行，`points` 只有两个数，怎么就对上了？可以想象把 `[3, -2]` 写在表头，每一行都照着这两个数去乘。NumPy 把这种做法叫作**广播**。

判断能不能广播，从右往左对齐形状。每一对长度要么相等，要么有一个是 `1`，缺的轴也按 `1` 算。这里 `(3, 2)` 遇到 `(2,)`，最后一轴都是 `2`，前面是 `3` 和 `1`，所以结果是 `(3, 2)`。

如果每个人有不同的加分，就把它们排成一列：`(3, 2) + (3, 1)` 会给每一行的两个数加上同一个值。广播通常省去了手动复制输入的步骤，不过结果数组仍然要占内存。

平方、开方、取对数也可以一次处理整个数组：

```python
a = np.array([1., 2., 3.])
print(a + 1)             # [2., 3., 4.]
print(a * a)             # [1., 4., 9.]，逐元素相乘
print(a ** 2)            # 平方；不要把 ^ 当乘方
print(np.sqrt(a))        # 逐元素开方
print(np.exp(a))         # 逐元素指数
print(np.log(a))         # 自然对数，输入应大于 0
print(np.maximum(a, 2))  # [2., 2., 3.]
```

### axis：按行还是按列 {#axis}

现在每个人的加分和扣分还分在两列。把这两列加起来，再加上起始分，就能得到总分。这里该写 `axis=0` 还是 `axis=1`？

```python
print(parts.sum(axis=1) + 1)  # [11.  3. 10.]，每人一个总分
print(parts.sum(axis=0))      # [27. -6.]，全班一共加了 27 分、扣了 6 分
print(parts.sum())            # 21.0，还没加起始分
```

拿不准时，想想**算完还要留下谁**。我们要给三个人各留一个分数，就把 `(3, 2)` 里的 `2` 合并掉。它在第 1 轴，所以写 `axis=1`。反过来，要算全班平均答对几题，就把三个人合起来，写 `X.mean(axis=0)`。

如果还想拿结果和原表做运算，`keepdims=True` 就派上用场了。比如，看看每个人的两项记录各自比全班平均值多多少：

```python
avg = X.mean(axis=0, keepdims=True)
print(avg)         # [[3. 1.]]，形状是 (1, 2)
print(X - avg)     # 每行都减去 [3, 1]
print(X.max(axis=1, keepdims=True).shape)  # (3, 1)
```

`keepdims=True` 会把刚才合并的轴留在原位，长度变成 `1`。按列求均值时，`(2,)` 也能对齐；按行求均值时，保留成 `(3, 1)` 才能让每一行减去自己的均值。`sum`、`mean`、`std`、`min`、`max` 都支持这两个参数。

### 矩阵乘法与预测误差 {#matmul}

刚才我们先乘、再按行求和。把两个分值竖着排成一列，矩阵乘法 `@` 就能一次完成这两步。机器学习里习惯把分值叫作**权重** `W`，把起始分叫作**偏置** `b`。

```python
W = points.reshape(2, 1)
b = 1.
prediction = X @ W + b
print(prediction)  # [[11.], [3.], [10.]]，形状是 (3, 1)
```

每个人有两个特征，正好对应两个权重，所以 `(3, 2) @ (2, 1)` 得到 `(3, 1)`。如果要同时预测 `C` 项结果，就给 `W` 准备 `C` 列：`(N, D) @ (D, C) → (N, C)`。这也是全连接层里常见的 `X @ W + b`。

三个分数都对上了。那 `prediction - y` 应该全是零吧？

```python
print(prediction - y)
# [[ 0.  8.  1.]
#  [-8.  0. -7.]
#  [-1.  7.  0.]]
```

看第一行就明白了：小林的 11 分，依次减掉了小林、小夏、小周的分数。`(3, 1)` 和 `(3,)` 广播成了 `(3, 3)`，只有对角线上的三项才是我们要的。

```python
target = y[:, None]    # 插入一个轴，和 reshape(-1, 1) 效果一样
assert prediction.shape == target.shape
print(prediction - target)  # [[0.], [0.], [0.]]
```

也可以直接写 `X @ points + b`，一维权重会让结果变成 `(3,)`，正好配原来的 `y`。两种写法都行，算误差之前让预测和标签的形状一致就好。

再往高维走，`@` 用最后两个轴做矩阵乘法，前面的轴按广播规则匹配。两个一维数组做 `@` 则得到一个标量。二维数组上 `np.dot(X, W)` 和 `X @ W` 等价，高维时规则有区别。

### 变形、转置与拼接 {#reshape}

要把每个人的记录从一行改成一列，`X.reshape(2, 3)` 和 `X.T` 都能得到两行三列。试着找一下小林的两个数 `4` 和 `1`：

```python
print(X.reshape(2, 3))  # [[4. 1. 2.]
                        #  [2. 3. 0.]]
print(X.T)              # [[4. 2. 3.]
                        #  [1. 2. 0.]]
```

只有转置后，第一列才是小林的完整记录。`reshape` 默认按行依次取数，再按新形状填进去；二维数组的 `.T` 则交换行和列。对更高维的数组，`.T` 会把所有轴的顺序反过来。

再来一场测验，怎么把两次记录放在一起？这取决于你以后想怎么查。

```python
second = np.array([[3., 1.], [4., 0.], [2., 1.]])
print(np.concatenate([X, second], axis=0).shape)  # (6, 2)，六条记录
print(np.concatenate([X, second], axis=1).shape)  # (3, 4)，每人四项数据
print(np.stack([X, second], axis=0).shape)        # (2, 3, 2)，按场次分开
```

`concatenate` 沿已有的轴拼，其他轴长度要相同；`stack` 新增一个轴，要求输入形状完全相同。按列拼之前，还得确认两张表里的人排在同样的位置。

只想展平成一维时，`X.ravel()` 可能共享原数据，`X.flatten()` 一定会复制。想把 `target` 从 `(3, 1)` 还原成 `(3,)`，可以用 `np.squeeze(target, axis=1)`。指定轴的好处是，即使只剩一个人，也不会顺手删掉样本轴。

## 准备训练数据 {#prepare}

接下来，我们要让模型自己猜分值。先解决两个问题：怎样把记录打乱，得分又不会跟错人？怎样处理新来的数据，才能和训练时用的是同一把尺子？

### 随机打乱与分批 {#batches}

最简单的办法是只打乱行号。比如抽到 `[2, 0, 1]`，就让答题记录和得分都按小周、小林、小夏的顺序排。

```python
rng = np.random.default_rng(42)
indices = rng.permutation(len(X))
X_shuffled, y_shuffled = X[indices], y[indices]

batch_size = 2
for start in range(0, len(X), batch_size):
    batch_indices = indices[start:start + batch_size]
    X_batch, y_batch = X[batch_indices], y[batch_indices]
    print(X_batch.shape, y_batch.shape)
```

三个人，每次取两个，最后一批就只剩一个。算这一批的平均误差时，分母要用 `len(X_batch)`。下一轮再调用一次 `rng.permutation`，就能重新排队。

`42` 是随机种子。用同样的环境、种子和调用顺序重跑，方便复现结果。连续调用同一个 `rng` 时，它会接着往下生成随机数。后面的例子还会用它来模拟答题记录和分数的波动：

```python
counts = rng.integers(0, 6, size=(3, 2))  # 0 到 5 的整数，不含 6
noise = rng.normal(0., 0.1, size=(3, 1))  # 均值为 0、标准差为 0.1 的正态分布
uniform = rng.uniform(-1., 1., size=3)    # 在 -1 到 1 之间均匀抽样
```

### 标准化与数据泄漏 {#standardization}

假设表里又多了一列「用时（秒）」。答对数只有个位数，用时却动辄几百秒。不同列的数值范围差得太远，梯度下降可能走得很慢。可以让每一列先减去自己的均值，再除以自己的标准差，这一步叫**标准化**。

拿一个小例子试试。前三个人都用了 300 秒，第四个人留作测试。

```python
X_train = np.array([[1., 300.], [2., 300.], [3., 300.]])
X_test = np.array([[4., 300.]])

mu = X_train.mean(axis=0, keepdims=True)
std = X_train.std(axis=0, keepdims=True)
scale = np.where(std < 1e-12, 1., std)  # 常量特征避免除以 0
X_train_scaled = (X_train - mu) / scale
X_test_scaled = (X_test - mu) / scale
print(X_test_scaled.round(2))  # [[2.45 0.  ]]
```

第一列的均值是 2，第四个人答对了 4 题，比训练集均值高约 2.45 个标准差。第二列人人相同，标准差为零，所以用 `1` 作除数。这里 `std` 默认用 `ddof=0`，计算方差时除以样本数。

要是给第四个人单独算均值，4 减去 4 就成了 0，反倒看不出他答得更多。要是把他也算进训练集的均值，模型又提前知道了测试数据的信息，这就叫**数据泄漏**。所以先划分数据，只用训练集算一次 `mu` 和 `scale`，验证、测试和实际预测都沿用这一套。

怎么划分也取决于想预测什么。想知道模型遇上陌生人表现如何，就按人分组，别让同一个人的多次记录分到两边。想预测下一场成绩，就用过去的记录训练，把后面的场次留作测试。

## 线性回归：学出计分规则 {#regression}

回到开头的问题。现在有 200 条答题记录，每条都按原来的规则算分，再加一点随机误差。我们拿 160 条给模型练习，剩下 40 条等它学完再拿出来。

### 用梯度下降拟合分值 {#training}

模型从 `W = 0`、`b = 0` 开始，第一轮给所有人打的都是零分。怎么知道下一轮该往哪边改？

先把每个人的预测误差平方，再求平均，得到**均方误差**（MSE）。平方让高估和低估不会互相抵消。对这个单输出模型，损失对每个预测值的导数是 `2 * error / N`。比如预测分偏高，导数就为正，往反方向调能让预测分降下来。

每个人的预测都用到了同一组权重。把各人的导数乘上对应的特征再加起来，就是 `X_train.T @ d_prediction`。偏置给每个人都加了一次，直接把导数相加就行。NumPy 不会自动求导，下面把这两步都写进了循环。

这段代码可以单独运行，只需要 NumPy。

```python
import numpy as np

rng = np.random.default_rng(42)
X = rng.integers(0, 6, size=(200, 2)).astype(np.float64)
y = X @ np.array([[3.], [-2.]]) + 1.
y += rng.normal(0., 0.1, size=y.shape)

# 先划分，后标准化
indices = rng.permutation(len(X))
train_idx, test_idx = indices[:160], indices[160:]
X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

mu = X_train.mean(axis=0, keepdims=True)
std = X_train.std(axis=0, keepdims=True)
scale = np.where(std < 1e-12, 1., std)
X_train = (X_train - mu) / scale
X_test = (X_test - mu) / scale

W = np.zeros((X_train.shape[1], 1), dtype=np.float64)
b = np.zeros((1, 1), dtype=np.float64)
learning_rate = 0.05

for step in range(1000):
    prediction = X_train @ W + b          # (160, 1)
    assert prediction.shape == y_train.shape
    error = prediction - y_train
    loss = np.mean(error ** 2)

    # 手工写出梯度；NumPy 不会自动替我们求导
    d_prediction = 2. * error / len(X_train)
    dW = X_train.T @ d_prediction         # (2, 160) @ (160, 1)
    db = d_prediction.sum(axis=0, keepdims=True)
    W -= learning_rate * dW
    b -= learning_rate * db

    if step % 200 == 0:
        print(f"step={step}, train_mse={loss:.6f}")

test_prediction = X_test @ W + b
test_mse = np.mean((test_prediction - y_test) ** 2)
print(f"test_mse={test_mse:.6f}")

# W、b 对应标准化后的输入；换回原始特征尺度再对比真实参数
W_original = W / scale.T
b_original = b - mu @ W_original
print("原始尺度权重：", W_original.ravel()) # 应接近 [3, -2]
print("原始尺度偏置：", b_original.item()) # 应接近 1
```

先看最后两行：两个权重应该接近 `3` 和 `-2`，偏置接近 `1`。也就是说，模型从记录里猜出了答对加几分、答错扣几分，甚至连起始分也猜出来了。测试误差没有降到零很正常，生成数据时我们特意给分数加了一点噪声。

为什么最后还要换算一次？训练时输入的是 `(X - mu) / scale`，所以 `W` 表示特征变化**一个标准差**时分数的变化。把它除以对应的标准差，才知道多答对**一道题**能加几分。减均值也挪动了起点，偏置要跟着调回来。

这里每一步都看完 160 条记录才更新参数，叫全批量梯度下降。想改成小批量，可以用[前面的分批循环](#batches)。零初始化也只适合这里这样的简单模型，多层网络的同层神经元如果全从相同的权重出发，可能会一直学到相同的东西。

### 保存模型，预测新记录 {#predict}

还记得小林吗？答对 4 题，答错 1 题。把模型存下来再读回去，看看它能不能给出接近 11 分的结果。接着上面的脚本运行，当前目录会写入 `linear_model.npz`，同名文件会被覆盖。

```python
np.savez("linear_model.npz", W=W, b=b, mu=mu, scale=scale)

with np.load("linear_model.npz", allow_pickle=False) as model:
    new_X = np.array([[4., 1.]])
    scaled = (new_X - model["mu"]) / model["scale"]
    new_prediction = scaled @ model["W"] + model["b"]
    print(new_prediction.item())  # 接近 11
```

这里存的是标准化后的 `W` 和 `b`，所以 `mu`、`scale` 也得一块带上。还可以用刚才换算出的原始参数再算一遍，两条路应该得到相同的分数：

```python
assert np.isfinite(W).all()                 # 排除 NaN、正负无穷大
assert np.isfinite(test_prediction).all()
original_prediction = new_X @ W_original + b_original
assert new_prediction.shape == original_prediction.shape
assert np.allclose(new_prediction, original_prediction)

# 浮点数比较不要依赖 ==
print(np.isclose(0.1 + 0.2, 0.3))            # True
```

浮点运算会有舍入误差，`isclose` 逐项判断两个数是否足够接近，`allclose` 则要求所有位置都足够接近。它们都允许广播，所以这里先单独比一次形状。

## 分类：从分数到概率 {#classification}

如果我们关心的是「还要练习、已经掌握、可以进阶」三个等级，模型可以给每个等级各打一个分。现在一行有三个数，分别表示模型有多倾向于把这个人分到对应的等级。这样的原始分数叫 `logits`，形状是 `(N, C)`，`C` 是类别数。

### Softmax 与准确率 {#softmax}

下面单独看两个人。第一个人的三个分数是 `1000、1001、1002`。看得出模型更倾向于第三类，但究竟有多大把握？用 Softmax 把每行分数换成一组总和为 1 的概率。

```python
import numpy as np

def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=1, keepdims=True)

logits = np.array([[1000., 1001., 1002.], [2., 1., 0.]])
probs = softmax(logits)
print(probs.round(3))     # [[0.090 0.245 0.665]
                          #  [0.665 0.245 0.090]]
print(probs.sum(axis=1))  # [1. 1.]

labels = np.array([2, 1])
predicted = probs.argmax(axis=1)
print(predicted)                    # [2 0]，每行最大值所在的列号
print(np.mean(predicted == labels))  # 0.5，两人里猜对了一人
```

为什么先减去一行里的最大值？直接求 `exp(1002)` 会溢出。把第一行平移成 `[-2, -1, 0]`，相当于给分子和分母同时乘上同一个因子，概率不变，指数也不会太大。这里的 `axis=1` 很重要：每个人的概率只在自己的三个等级里分配。

如果只需要知道哪一类得分最高，直接用 `logits.argmax(axis=1)` 就行。顺便区分一下另一个常见函数 ReLU：`np.maximum(x, 0.)` 只是把负数截成零，常用在隐藏层，算出来的值不一定加起来等于 1。

### 真实类别与交叉熵 {#cross-entropy}

准确率只看猜没猜对。假如两次都猜错了，一次给正确答案留了 40% 的概率，另一次只留了 1%，交叉熵会让后一次付出更大的代价。

先从每一行里挑出真实类别对应的概率。标签从 `0` 开始，最大是 `C - 1`，所以这里要取第 0 行第 2 列和第 1 行第 1 列：

```python
rows = np.arange(len(labels))
correct_probs = probs[rows, labels]
print(correct_probs.round(3))  # [0.665 0.245]

# 直接从原始分数算对数概率，避免极小的概率先被舍入成 0
shifted = logits - logits.max(axis=1, keepdims=True)
log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
loss = -log_probs[rows, labels].mean()
print(round(float(loss), 3))  # 0.908
```

这里的损失是两个人的平均负对数概率。真实类别的概率越接近 1，这一项就越接近 0。用整数标签就能算出损失；如果后面的代码需要 one-hot 编码，再用 `np.eye(logits.shape[1])[labels]` 转换即可。

## 文件读写 {#files}

刚才保存模型用了 `.npz`，因为四个数组下次还要一起用。如果只想存一张表，或者要发给别人用表格软件打开，可以按下面的用途选。

| 格式 | 常用函数 | 适合场景 |
| --- | --- | --- |
| `.npy` | `np.save` / `np.load` | 保存一个数组，保留形状与 dtype |
| `.npz` | `np.savez` / `np.savez_compressed` / `np.load` | 在一个文件中保存多个命名数组 |
| CSV / 文本 | `np.savetxt` / `np.loadtxt` / `np.genfromtxt` | 与表格软件或其他程序交换简单表格数据 |

下面三个例子共用一份数据，按顺序运行会把文件写进当前工作目录下的 `numpy_data` 文件夹。想知道具体写到了哪儿，可以看 `data_dir.resolve()`。保存时会覆盖同名文件。最后的 [MNIST 示例](#mnist) 可以单独看。

### 单个数组：.npy {#npy}

```python
from pathlib import Path
import numpy as np

data_dir = Path("numpy_data")
data_dir.mkdir(parents=True, exist_ok=True)  # 自动创建输出目录

features = np.array([[4, 1], [2, 2], [3, 0]], dtype=np.float32)
feature_path = data_dir / "features.npy"
np.save(feature_path, features, allow_pickle=False)
loaded_features = np.load(feature_path, allow_pickle=False)

print(loaded_features.shape)  # (3, 2)
print(loaded_features.dtype)  # float32
np.testing.assert_array_equal(loaded_features, features)
```

读回来还是三行两列，连 `float32` 都保留了。这些信息和数值一起存在二进制文件里。给 `np.save` 的路径如果没写 `.npy`，它会自动补上；`np.load` 则需要完整文件名。

### 多个数组：.npz {#npz}

再把三个人的得分放进来。这次给两份数组分别起个名字，读的时候就不用猜哪份是哪份了。

```python
scores = np.array([11., 3., 10.])
dataset_path = data_dir / "dataset.npz"
np.savez_compressed(dataset_path, X=features, y=scores)

with np.load(dataset_path, allow_pickle=False) as dataset:
    print(dataset.files)  # ['X', 'y']，保存时指定的名称
    loaded_X = dataset["X"]
    loaded_y = dataset["y"]

print(loaded_X.shape, loaded_y.shape)  # (3, 2)、(3,)
```

`with` 结束时文件就关了，已经取出的 `loaded_X` 和 `loaded_y` 还能继续用。想省下压缩和解压的时间，可以像保存模型时那样用 `np.savez`。磁盘空间比较紧张时，再试试 `np.savez_compressed`，能省多少取决于数据。

### 表格交换：CSV {#csv}

要把答题记录发给别人看，就把列名也写进去。写入时用逗号分列，读回时跳过第一行列名。

```python
csv_path = data_dir / "features.csv"
np.savetxt(
    csv_path, features, delimiter=",", fmt="%.8g",
    header="correct,wrong", comments="", encoding="utf-8",
)

csv_features = np.loadtxt(
    csv_path, delimiter=",", skiprows=1,
    dtype=np.float32, ndmin=2, encoding="utf-8",
)
print(csv_features)
np.testing.assert_allclose(csv_features, features)
```

打开文件，第一行应该是 `correct,wrong`。`comments=""` 去掉了默认的 `#` 前缀，`skiprows=1` 跳过这一行。`ndmin=2` 则保证只有一条记录时，读出来的表依旧有行和列。

`%.8g` 最多保留 8 位有效数字，浮点数转成文本可能损失精度，需要原样保存时选 `.npy`。如果别人发来的表最后一列是得分，读进 `table` 以后，用 `table[:, :-1]` 取特征，用 `table[:, -1]` 取得分。

`loadtxt` 适合格式规整的数值表。遇到空白字段，可以用 `np.genfromtxt(path, delimiter=",", skip_header=1, filling_values=np.nan, ndmin=2)`，再检查哪些值缺失。表里混着姓名、引号和文本时，用 Python 的 `csv` 模块或 pandas 先把数值列挑出来更方便。

### MNIST 图片：IDX {#mnist}

如果手里有一份 MNIST 手写数字数据，可能会看到一个叫 `train-images-idx3-ubyte` 的文件。明明是灰度图，名字里怎么有个 `3`？这里的 `3` 数的是数组的三个轴：**图片数量、高度、宽度**。`ubyte` 表示一个像素占一个字节，取值从 0 到 255。

未压缩图片文件的前 16 字节是文件头，其中四个整数都采用**大端序、32 位无符号整数**编码：

| 字节偏移 | 含义 | 标准 MNIST 训练图片文件中的值 |
| --- | --- | --- |
| 0–3 | 魔数，用于识别文件类型 | `2051`，即十六进制 `0x00000803` |
| 4–7 | 图片数量 | `60000` |
| 8–11 | 每张图片的行数（高度） | `28` |
| 12–15 | 每张图片的列数（宽度） | `28` |
| 16 起 | 像素数据，逐张图片、逐行排列 | 共 `60000 * 28 * 28` 字节 |

`np.load` 不认识 IDX 的文件头。好在我们已经知道每个数放在哪里，可以先读出图片尺寸，核对剩下的字节数，最后用前面学过的 `reshape` 把像素排成 `(N, H, W)`。下面这个函数可以单独复制使用。

```python
from pathlib import Path
import struct
import numpy as np

def load_idx3_images(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到 IDX 图片文件：{path.resolve()}。"
            "请手动准备并解压数据，或修改文件路径；本函数不会自动下载。"
        )

    with path.open("rb") as f:
        header = f.read(16)
        if len(header) != 16:
            raise ValueError("IDX 图片文件头不完整，应为 16 字节")

        magic, count, rows, cols = struct.unpack(">4I", header)
        if magic != 2051:
            raise ValueError(f"不是 idx3-ubyte 图片文件：魔数为 {magic}，应为 2051")
        if count == 0 or rows == 0 or cols == 0:
            raise ValueError("图片数量、高度和宽度必须大于 0")

        expected_pixels = count * rows * cols
        f.seek(0, 2)  # 移到文件末尾，检查实际字节数
        if f.tell() != 16 + expected_pixels:
            raise ValueError("文件长度与文件头不符：文件可能损坏、截断或类型不正确")

        f.seek(16)
        pixels = np.fromfile(f, dtype=np.uint8, count=expected_pixels)

    return pixels.reshape(count, rows, cols)
```

`struct.unpack(">4I", header)` 中，`>` 表示大端序，`4I` 表示四个 32 位无符号整数。像素本身每个只有一个字节，因此用 `np.uint8` 读取时不涉及多字节字节序转换。函数会将全部图片读入内存，适合 MNIST 这样的小型数据集。

如果手头是 `.gz` 压缩包，先手动解压，再把下面的 `image_path` 换成解压后的文件路径。没有本地数据的话，可以跳过这段。

```python
image_path = Path("numpy_data/mnist/train-images-idx3-ubyte")
images = load_idx3_images(image_path)
print(images.shape, images.dtype)  # 标准训练集：(60000, 28, 28)、uint8

# 先取一小批，转换为浮点数，并把像素值从 [0, 255] 缩放到 [0, 1]
image_batch = images[:32].astype(np.float32) / 255.0
flat_batch = image_batch.reshape(len(image_batch), -1)
print(flat_batch.shape)  # 标准 MNIST：(32, 784)，可送入全连接层

# 如果模型约定使用 (N, C, H, W)，显式增加单通道轴
channel_batch = image_batch[:, None, :, :]
print(channel_batch.shape)  # 标准 MNIST：(32, 1, 28, 28)
```

一张图有 `28 × 28 = 784` 个像素。展平之后，每张图占一行，每个像素就是一列特征，又回到了开头的 `(N, D)`。MNIST 用 `0` 表示黑色、`255` 表示白色，转成浮点数再除以 `255.0` 就能缩放到 `[0, 1]`。这个范围事先就知道，不需要像[标准化](#standardization)那样从训练集估计。

图片文件**不包含类别标签**。对应标签通常位于 `train-labels-idx1-ubyte`，其魔数是 `2049`，文件头只有 8 字节（魔数与标签数量）；不能用上面的图片函数读取。训练时须确保图片与标签数量一致，并保持原始顺序对应。

## 排错与练习 {#reference}

如果算出来的结果不太对，先挑一条能手算的记录。比如小林这行，`4 × 3 - 1 × 2 + 1 = 11`。单独算是对的，放回整批数据就错了，可以从数组的形状、求和的轴和样本顺序查起。

### 常见错误速查 {#troubleshooting}

| 现象 | 优先检查 |
| --- | --- |
| `matmul` 提示维度不匹配 | `@` 两边的内侧维度是否相同 |
| 运行不报错，损失却很奇怪 | [预测和标签](#matmul)是否从 `(N, 1)` 与 `(N,)` 广播成了 `(N, N)` |
| 每条样本的概率之和不是 1 | [Softmax](#softmax) 是否误写成了对整个批次求和 |
| 训练时出现整数类型转换错误 | 权重是否用整数数组初始化 |
| 改了切片，原数据也变了 | 是否共享视图；需要独立数据时使用 `.copy()` |
| 样本和标签不再对应 | `X` 与 `y` 是否用了[同一组行号](#batches) |
| 出现 `NaN`、`inf` | 除零、非法对数、指数溢出，或学习率过大 |
| 测试成绩异常好或上线变差 | 是否泄漏测试集信息，推理时是否使用训练集的标准化参数 |

**文件读不进来时**，先用 `Path.cwd()` 看看程序从哪里找文件，再核对后缀和实际路径。Windows 下可以写 `Path("D:/project/data/train.npy")`，避免反斜杠被当成转义符。`mkdir` 只会建目录，里面的数据还得另行准备。

如果 `np.load` 提示文件里有对象数组，先确认保存时有没有把整个字典当作一个数组写进去。加载普通数值数组时保留 `allow_pickle=False` 就好，加载来源不明的 pickle 数据可能执行代码。

如果是内存放不下，可以用 `np.load(path, mmap_mode="r", allow_pickle=False)` 只读映射 `.npy` 文件，按需取出一部分。后续运算仍可能分配大数组，压缩的 `.npz` 也不适合这样读取。

### 练习与参考资料 {#practice}

最直接的练习是把起始分从 `1` 改成 `5`。只改生成 `y` 的那一行，重新训练。先猜猜最后打印的三个参数里，哪一个会明显变化？

1. 给出 `X: (32, 8)`、`W: (8, 3)`、`b: (1, 3)`，先手写 `X @ W + b` 的形状，再运行验证。
2. 用 `keepdims=True` 把矩阵每一行减去该行均值，检查结果的每行均值是否接近 0。
3. 把线性回归案例改成小批量训练，注意每轮重新生成打乱索引。
4. 把标签刻意改成 `(N,)`，观察错误广播，再用形状断言提前阻止它。
5. 把同一个特征矩阵分别保存为 `.npy` 和 CSV，重新读取，比较形状、dtype 与数值是否一致。

**查参数和返回值**，可以从这几页 NumPy 官方文档入手：

- [NumPy 初学者入门](https://numpy.org/doc/stable/user/absolute_beginners.html)
- [广播规则](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [副本与视图](https://numpy.org/doc/stable/user/basics.copies.html)
- [随机数生成器](https://numpy.org/doc/stable/reference/random/generator.html)
- [NumPy 文件读写](https://numpy.org/doc/stable/reference/routines.io.html)

---

由 ChatGPT-6.3 Astra 编写
