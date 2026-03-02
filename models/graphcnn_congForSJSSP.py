import torch
import torch.nn as nn
import torch.nn.functional as F
from models.mlp import MLP
# import sys
# sys.path.append("models/")

'''
class Attention(nn.Module):
    def __init__(self): 
        super(Attention, self).__init__()

    def forward(self, g_fea, candidates_feas):
        attention_score = torch.mm(candidates_feas, g_fea.t())
        attention_weight = F.softmax(attention_score, dim=0)
        representation_weighted = torch.mm(attention_weight.t(), candidates_feas)
        feas_final = torch.cat((g_fea, representation_weighted), dim=1)
        return feas_final
'''

# 图神经网络--GIN得到节点表示
class GraphCNN(nn.Module):
    def __init__(self,
                 num_layers,
                 num_mlp_layers,
                 input_dim,
                 hidden_dim,
                 # final_dropout,
                 learn_eps,
                 neighbor_pooling_type,
                 device):
        '''
        num_layers: number of layers in the neural networks (INCLUDING the input layer)  包括输入层在内的神经网络层数
        num_mlp_layers: number of layers in mlps (EXCLUDING the input layer)  不包括输入层的多层感知机层数
        input_dim: dimensionality of input features 输入特征的维度
        hidden_dim: dimensionality of hidden units at ALL layers 隐藏层的维度
        output_dim: number of classes for prediction 输出的维度--预测的类别数
        final_dropout: dropout ratio on the final linear layer 最后一个线性层的dropout ratio
        learn_eps: If True, learn epsilon to distinguish center nodes from neighboring nodes. If False, aggregate neighbors and center nodes altogether.
        学习率 如果为真，也就是中心节点，学习 epsilon 以区分中心节点和相邻节点，如果为假，为邻居节点，采用聚合参数
        neighbor_pooling_type: how to aggregate neighbors (mean, average, or max)
        聚合类型：如何聚合邻居节点-均值/平均/最大
        device: which device to use 设备-cpu/gpu
        '''
        super(GraphCNN, self).__init__()
        # self.final_dropout = final_dropout
        self.device = device
        self.num_layers = num_layers
        self.neighbor_pooling_type = neighbor_pooling_type
        self.learn_eps = learn_eps
        # common out the eps if you do not need to use it, otherwise the it will cause
        # error "not in the computational graph" 如果不用eps则注释掉，否则会报错：不在计算图中
        # if self.learn_eps:
        #     self.eps = nn.Parameter(torch.zeros(self.num_layers - 1))

        # List of MLPs
        # nn.ModuleList，它是一个储存不同 module，并自动将每个 module 的 parameters 添加到网络之中的容器。
        self.mlps = torch.nn.ModuleList()
        # List of batchnorms applied to the output of MLP (input of the final prediction linear layer)
        # 应用到输出MLP的batchnorms ---也就是最终预测层的输入
        self.batch_norms = torch.nn.ModuleList()
        # 初始化MLP的每一层--包含输入、隐藏层和输出
        for layer in range(self.num_layers-1):
            if layer == 0:
                self.mlps.append(MLP(num_mlp_layers, input_dim, hidden_dim, hidden_dim))
            else:
                self.mlps.append(MLP(num_mlp_layers, hidden_dim, hidden_dim, hidden_dim))

            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

    def next_layer_eps(self, h, layer, padded_neighbor_list = None, Adj_block = None):
        # pooling neighboring nodes and center nodes separately by epsilon reweighting.
        # 通过epsilon重载分别池化邻居节点和中心节点

        if self.neighbor_pooling_type == "max":
            # If max pooling
            pooled = self.maxpool(h, padded_neighbor_list)
        else:
            # If sum or average pooling
            pooled = torch.mm(Adj_block, h)  #矩阵乘法
            if self.neighbor_pooling_type == "average":
                # If average pooling
                degree = torch.mm(Adj_block, torch.ones((Adj_block.shape[0], 1)).to(self.device))
                pooled = pooled/degree

        # Reweights the center node representation when aggregating it with its neighbors
        # 当聚合邻居节点时重载中心节点
        pooled = pooled + (1 + self.eps[layer])*h   #GIN节点聚合---pooled=h(k)=h(k-1)+h(k-1)*(1+eps(k))
        pooled_rep = self.mlps[layer](pooled)     #节点聚合经过MLP再经过batch_norms做归一化
        h = self.batch_norms[layer](pooled_rep)

        # non-linearity 非线性激活函数
        h = F.relu(h)
        return h

    def next_layer(self, h, layer, padded_neighbor_list = None, Adj_block = None):

        # pooling neighboring nodes and center nodes altogether
        # 聚合中心节点和邻居节点
        if self.neighbor_pooling_type == "max":
            # If max pooling
            pooled = self.maxpool(h, padded_neighbor_list)
        else:
            # If sum or average pooling
            # print(Adj_block.dtype)
            # print(h.dtype)
            pooled = torch.mm(Adj_block, h)  #torch.mm-矩阵乘法，此处为聚合节点与w参数矩阵相乘-为最终的节点嵌入
            if self.neighbor_pooling_type == "average":
                # If average pooling
                degree = torch.mm(Adj_block, torch.ones((Adj_block.shape[0], 1)).to(self.device))
                pooled = pooled/degree
        # representation of neighboring and center nodes
        pooled_rep = self.mlps[layer](pooled)
        h = self.batch_norms[layer](pooled_rep)

        # non-linearity
        h = F.relu(h)
        return h

    def forward(self,
                x,
                graph_pool,     #表示池化矩阵
                padded_nei,
                adj):           #邻接矩阵

        x_concat = x
        graph_pool = graph_pool

        if self.neighbor_pooling_type == "max":
            padded_neighbor_list = padded_nei
        else:
            Adj_block = adj

        # list of hidden representation at each layer (including input)
        # 每一层的隐藏代表，包括输入层
        h = x_concat

        for layer in range(self.num_layers-1):
            #此处的learn_eps用以分别中心节点和邻居节点 学习率如果为真，也就是中心节点，学习epsilon以区分中心节点和相邻节点，如果为假，为邻居节点，采用聚合参数
            #如果是max聚合且学习率不为零则使用padded_neighbor_list进行聚合
            if self.neighbor_pooling_type == "max" and self.learn_eps:
                h = self.next_layer_eps(h, layer, padded_neighbor_list=padded_neighbor_list)
            #如果不是max且学习率不为零，则用Adj_block*h聚合
            elif not self.neighbor_pooling_type == "max" and self.learn_eps:
                h = self.next_layer_eps(h, layer, Adj_block=Adj_block)
            #如果学习率为零
            elif self.neighbor_pooling_type == "max" and not self.learn_eps:
                h = self.next_layer(h, layer, padded_neighbor_list=padded_neighbor_list)
            elif not self.neighbor_pooling_type == "max" and not self.learn_eps:
                h = self.next_layer(h, layer, Adj_block=Adj_block)

        h_nodes = h.clone()         #节点向量，160*2-->160*64,64代表输出向量中每个节点的维度,就是输入为2维,变成了64维
        # print(graph_pool.shape, h.shape)
        pooled_h = torch.sparse.mm(graph_pool, h)       #代表图的矩阵。对于Pooling，我们可以理解成一个图到图的映射
        # pooled_h = graph_pool.spmm(h)
        #节点嵌入的含义暂时理解为前者是对加工时间、预估完工时间的下限和是否被处理的一种表示。后者是对整个图的结构表示，也就是约束关系和处理顺序。
        return pooled_h, h_nodes


if __name__ == '__main__':

    ''' Test attention block
    attention = Attention()
    g = torch.tensor([[1., 2.]], requires_grad=True)
    candidates = torch.tensor([[3., 3.],
                               [2., 2.]], requires_grad=True)

    ret = attention(g, candidates)
    print(ret)
    loss = ret.sum()
    print(loss)

    grad = torch.autograd.grad(loss, g)

    print(grad)
    '''