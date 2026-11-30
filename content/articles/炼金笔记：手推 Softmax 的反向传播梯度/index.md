+++
title = "炼金笔记：手推 Softmax 的反向传播梯度"
summary = "博主学习神经网络的时候在这里卡壳了，特此写个笔记，省得以后忘记。哦对了，这个是逐项求导法的，不是雅可比矩阵法。雅可比矩阵法我后面学明白了再来写博客。"
date = 2026-11-30T22:00:00+08:00

tags = ['数学', '推导', '深度学习']
+++

{{< katex >}}


## 缘起

博主看完鱼书之后感觉有点膨胀了，于是想要用神经网络实现一个简单的数轴二分类，也想为后面的学习奠定基础。虽然数轴二分类看着简单，对计算机而言，不过是一个简单的大于、小于判断。但是让我这种新手，用神经网络实际写一遍，发现还真不容易。

在这里，我用的输出层是softmax，损失函数是均方误差（即mse）。虽然分类任务通常使用交叉熵误差，而不是均方误差，但为了先把整个神经网络的训练流程跑通，我这里还是选择了mse。毕竟目前只是一个简单的练习任务，先把梯度下降的基本原理弄明白更重要。至于损失函数的选择，后面有机会再深入研究。而且我也只是刚刚开始接触神经网络，也只会用梯度下降算法。自然而然的，就得求每一个节点的梯度。

其中，最难求的就是softmax的梯度了。

## 基本定义

求梯度之前，先定义一下公式吧：

> softmax: \(p_j=\frac{e^{z_j}}{\sum_{k=1}^{n}e^{z_k}}\)
>
> mse: \(L = \frac{1}{n}\sum_{k=1}^{n}(p_k-y_k)^2\)

可能我的均方误差（mse）函数和其他资料中存在系数上的差异，例如，有些定义会在前面乘以 \(1/2\) 但是无伤大雅，最小值对应的位置不会改变，只是影响数值而已。数值变了也没关系，毕竟是和自己比🤓

再定义一下字母：
> \(z\) 是softmax函数的输入，也称为logits（未归一化的预测分数）
>
> \(p\) 是softmax函数输出的概率
>
> \(y\) 是监督学习中的目标值（标签）
>
> \(n\) 是分类任务的类别数量（即 Softmax 输入向量的维度）
>
> \(L\) 是损失值
>
> \(e\) 是自然常数

其中 \(z\) \(p\) \(y\) 都是向量。所以各个分量都有下标。

## 明确目标
在中学，老师告诉我写数学题的时候一定要清楚目标是什么，要有目的性地推导。所以这里我们也明确一下目标，即要求出 \(L\) 对于 \(z_i\) 的偏导数，即：
$$  \frac{\partial L}{\partial z_i} $$
因为 \(L=mse(p),p=softmax(z)\)，根据偏导数复合函数的链式法则，可以获得以下式子：
$$  \frac{\partial L}{\partial z_i} = \sum_{j=1}^n \frac{\partial L}{\partial p_j}\cdot \frac{\partial p_j}{\partial z_i}\tag{1}$$
这里的求和符号尤为关键。博主当时就在这里翻车了，具体翻车情况可以看常见错误一章。反正要记住这个求和。

上述式子等号右边两项是我们关心的。其中 \(\frac{\partial L}{\partial p_j}\) 项是mse函数的梯度，我们暂不关心，我这里直接给出解析式：
$$ \frac{\partial L}{\partial p_j} = \frac{2}{n}(p_j-y_j) $$
具体怎么算我懒得写了。其实也不难，我觉得稍微推导一下就出来了。

目前我们只关心第二项，即 \(\frac{\partial p_j}{\partial z_i}\) 项。目前也明确了要推导的目标：即算出 \(\frac{\partial p_j}{\partial z_i}\) 的解析表达式。

## 推导梯度
**现在可以拿个笔算一算，帮博主检验一下。**

根据softmax定义式：
$$ p_j =  \frac{e^{z_j}}{\sum_{k=1}^{n}e^{z_k}}$$
令 \(S = \sum_{k=1}^{n}e^{z_k}\) ，注意S不是常数：
$$ p_j = \frac{e^{z_j}}{S} \tag{2}$$
把 \(p_j\) 代进要求的算式：
$$ \frac{\partial p_j}{\partial z_i} = \frac{\partial}{\partial z_i} \cdot \frac{e^{z_j}}{S} = \frac{\frac{\partial e^{z_j}}{\partial z_i}S-e^{z_j}\frac{\partial S}{\partial z_i}}{S^2} \tag{3}$$
其中：
$$ \frac{\partial S}{\partial z_i} =\frac{\partial}{\partial z_i} \cdot \sum_{k=1}^{n}e^{z_k}=e^{z_i}$$
代回式（3）：
$$ \frac{\partial p_j}{\partial z_i} = \frac{\frac{\partial e^{z_j}}{\partial z_i}S-e^{z_j}e^{z_i} }{S^2} = \frac{\partial e^{z_j}}{\partial z_i} \cdot \frac{1}{S}-\frac{e^{z_j}e^{z_i}}{S^2} \tag{4}$$
但是这里面仍有一项 \(\frac{\partial e^{z_j}}{\partial z_i}\) 一直算不出解析式。具体问题就是 \(i=j\) 和 \(i \neq j\) 的时候会各自出现不同结果：
$$ \frac{\partial e^{z_j}}{\partial z_i} =  \left \{ \begin{matrix} e^{z_i} , i = j\\ 0  , i \neq j\end{matrix} \right .$$

于是数学家脑子一转，引入了克罗内克函数（Kronecker delta）\(\delta _{ij}\):
$$ \delta _{ij} = \left \{ \begin{matrix} 1,i=j\\0,i \neq j\end{matrix} \right . $$

这样，式（4）就能被表示出来了：
$$\frac{\partial p_j}{\partial z_i} = \frac{\delta _{ij} e^{z_i}}{S}-\frac{e^{z_j}e^{z_i}}{S^2}$$

根据式（2），上式可以进行一个化简：
$$ \frac{\partial p_j}{\partial z_i} = \delta _{ij}p_i - p_i p_j = p_i(\delta _{ij}-p_j)$$
好的，其实我们的目的已经达成了，已经算出来了\(\frac{\partial p_j}{\partial z_i}\) 的解析表达式，但是里面有个 \(\delta _{ij}\) 让我很不爽。如果直接使用这个公式计算梯度，就需要考虑不同下标之间的情况。对于实际编程来说很难受，不行，必须得再推导把 \(\delta _{ij}\) 消掉。

其实有个方法，我们直接算\(\frac{\partial L}{\partial z_i}\)。这个式子里面有个求和，通过将 \(i=j\) 这一项单独提取出来，可以把 \(\delta _{ij}\) 消掉。

令 \(\mathrm{d}p_j = \frac{\partial L}{\partial p_j}\)：
$$ \frac{\partial L}{\partial z_i} = \sum_{j=1}^n \frac{\partial L}{\partial p_j}\cdot \frac{\partial p_j}{\partial z_i} =  \sum_{j=1}^n \mathrm{d}p_j \cdot p_i(\delta _{ij}-p_j)$$
这里注意看下标，只有带 \(j\) 下标的才是需要被求和的。所以可以把 \(p_i\) 提出来：
$$\frac{\partial L}{\partial z_i} =  p_i\sum_{j=1}^n \mathrm{d}p_j \cdot(\delta _{ij}-p_j)$$
试着把求和拆开，单独区分 \(i=j\) 和 \(i \neq j\) 两个情况，这样就可以用一个加号消掉 \(\delta _{ij}\) ：
$$\frac{\partial L}{\partial z_i} = p_i [ \underbrace{\mathrm{d}p_i(1-p_i)}_{i=j\text{项}} + \sum_{\substack{j=1\\j \neq i}}^n\underbrace{\mathrm{d}p_j \cdot(0-p_j)}_{i \neq j\text{项}}]$$
化简：
$$\frac{\partial L}{\partial z_i} = p_i ( \mathrm{d}p_i \underbrace{-\mathrm{d}p_i \cdot p_i}_{i=j\text{项}} + \sum_{\substack{j=1\\j \neq i}}^n \underbrace{- \mathrm{d}p_j \cdot p_j}_{i \neq j\text{项}})$$
欸？好像两项构造上恰好是一样的？也就是说 \(i=j\) 项可以重新缩回求和里面！好耶！

最终结果：
$$\frac{\partial L}{\partial z_i} = p_i(\mathrm{d}p_i-\sum_{j=1}^n\mathrm{d}p_j\cdot p_j)$$
恭喜恭喜，终于推导出了softmax输出分量对输入分量的偏导数，把他看成梯度也无妨。

## 常见错误
博主在式（1）前后说了有一个非常容易犯的错误，就是忘加求和，直接使用链式法则：
$$  \frac{\partial L}{\partial z_i} = \frac{\partial L}{\partial p_j}\cdot \frac{\partial p_j}{\partial z_i}$$
第一眼看上去感觉没啥问题，其实问题很大。

简单来说，Softmax 的每一个输出分量 \(p_j\)，都不仅仅受到对应输入 \(z_j\) 的影响，还会受到其他所有输入分量的影响。因此，当我们求损失函数 \(L\) 对某一个输入 \(z_i\) 的偏导数时，必须考虑所有输出分量 \(p_j\) 对损失函数的贡献，也就需要使用求和。

复杂来说，我懒得写了。

## 总结
至此，我们就完成了整个推导过程。

需要注意的是，Softmax 本身的偏导数和损失函数对 Softmax 输入的偏导数是两个不同的概念。前者描述的是 Softmax 输出对输入的变化关系，后者则是在此基础上结合链式法则得到的最终梯度。

最后看看我的数轴二分类代码
```Python
import numpy as np

i = np.array([[1]]) #输入

y = np.array([[1,0]]) #参考结果 大于0是[[1,0]]  小于0是[[0,1]]

w = np.array([[1.0,2.0]]) #权重与偏置
b = np.array([[2.0,1.0]]) 

ita = 0.01 #学习率

def softmax(x): #输出函数
    e_x = np.exp(x-x.max())
    return e_x / e_x.sum()

def mse(p,y): #损失函数
    return np.mean((p-y)**2)

for step in range(5000):
    #生成学习样本
    i = np.array([[np.random.uniform(-1, 1)]])
    if(i[0,0]>0):
        y = np.array([[1,0]])
    else:
        y = np.array([[0,1]])
    
    #前向传播
    z = i@w + b #原始输出
    p = softmax(z)

    #反向传播
    dp = 2*(p - y) / p.size
    dz = p*(dp - np.sum(dp*p))
    db = dz
    dw = i.T@dz

    #SGD更新权重
    w -= ita*dw
    b -= ita*db

#测试
i=np.array([[1]])
z = i@w + b
p = softmax(z)
print(p)
```