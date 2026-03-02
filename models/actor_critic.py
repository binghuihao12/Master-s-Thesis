import torch.nn as nn
from models.mlp import MLPActor
from models.mlp import MLPCritic
import torch.nn.functional as F
from models.graphcnn_congForSJSSP import GraphCNN
import torch

# 演员计算概率，也就是未来可能选择的动作，评论家评估这一动作的收益/正确性
class ActorCritic(nn.Module):
    def __init__(self,
                 n_j,
                 n_m,
                 # feature extraction net unique attributes: 特征提取网唯一属性
                 num_layers,
                 learn_eps,
                 neighbor_pooling_type,
                 input_dim,
                 hidden_dim,
                 # feature extraction net MLP attributes: 特征提取MLP属性
                 num_mlp_layers_feature_extract,
                 # actor net MLP attributes: 演员MLP属性
                 num_mlp_layers_actor,
                 hidden_dim_actor,
                 # actor net MLP attributes: 评论家MLP属性
                 num_mlp_layers_critic,
                 hidden_dim_critic,
                 # actor/critic/feature_extraction shared attribute
                 device
                 ):
        super(ActorCritic, self).__init__()
        # job size for problems, no business with network  工件数
        self.n_j = n_j
        # machine size for problems, no business with network  机器数
        self.n_m = n_m
        self.n_ops_perjob = n_m
        self.device = device
        # 此处feature-extarct为图神经网络的表示--特征提取
        self.feature_extract = GraphCNN(num_layers=num_layers,
                                        num_mlp_layers=num_mlp_layers_feature_extract,
                                        input_dim=input_dim,
                                        hidden_dim=hidden_dim,
                                        learn_eps=learn_eps,
                                        neighbor_pooling_type=neighbor_pooling_type,
                                        device=device).to(device)
        # 演员-评论家则是神经网络强化学习部分
        self.actor = MLPActor(num_mlp_layers_actor, hidden_dim*2, hidden_dim_actor, 1).to(device)
        self.critic = MLPCritic(num_mlp_layers_critic, hidden_dim, hidden_dim_critic, 1).to(device)

    def forward(self,
                x,
                graph_pool,
                padded_nei,
                adj,
                candidate,
                mask,
                ):
        #h_nodes维度[n_m*n_j,64]即node*64，h_pooled维度是1*64，固定维度
        h_pooled, h_nodes = self.feature_extract(x=x,
                                                 graph_pool=graph_pool,
                                                 padded_nei=padded_nei,
                                                 adj=adj)
        # prepare policy feature: concat omega feature with global feature 准备策略特征：连接ω和全局特征
        # candidate为[1,工件数]维度，dummy张量的形状将为[1, 工件数, h_nodes第二维度]-->[1,20,64]，并且在每个维度上的值将根据candidate张量的值进行复制和扩展
        dummy = candidate.unsqueeze(-1).expand(-1, self.n_j, h_nodes.size(-1))
        # h_nodes.reshape(dummy.size(0), -1, dummy.size(-1))
        # 表示h_node[node,64]第一个维度与dummy的第一个维度相同是1，即，第二维度为-1，即根据剩余维度自动计算，第三维度与dummy的最后一个维度相同，是64。
        # 也就是h_node形状变为[1,node,64]-->[1,100,64]
        # torch.gather(input, dim, index): 该函数从input张量中按照index张量提供的索引值收集数据。
        # 在这里，input是通过重塑后的h_nodes张量，dim=1表示在第1维度上进行索引操作，index=dummy是你之前计算得到的张量。
        # 得到的candidate_feature维度与dummy一致为[1,n_j(20),64],但元素是candidate中对应元素
        candidate_feature = torch.gather(h_nodes.reshape(dummy.size(0), -1, dummy.size(-1)), 1, dummy)
        # 将h_pooled张量在每个维度上扩展为candidate_feature张量的对应维度大小。这将使得h_pooled张量的形状变为与candidate_feature相同的形状。
        # 也就是h_pooled_repeated大小为[1,20,64]
        h_pooled_repeated = h_pooled.unsqueeze(1).expand_as(candidate_feature)

        '''# prepare policy feature: concat row work remaining feature
        durfea2mat = x[:, 1].reshape(shape=(-1, self.n_j, self.n_m))
        mask_right_half = torch.zeros_like(durfea2mat)
        mask_right_half.put_(omega, torch.ones_like(omega, dtype=torch.float))
        mask_right_half = torch.cumsum(mask_right_half, dim=-1)
        # calculate work remaining and normalize it with job size
        wkr = (mask_right_half * durfea2mat).sum(dim=-1, keepdim=True)/self.n_ops_perjob'''

        # concatenate feature 连接功能
        # concateFea = torch.cat((wkr, candidate_feature, h_pooled_repeated), dim=-1)
        concateFea = torch.cat((candidate_feature, h_pooled_repeated), dim=-1)
        candidate_scores = self.actor(concateFea)

        # perform mask
        mask_reshape = mask.reshape(candidate_scores.size())
        candidate_scores[mask_reshape] = float('-inf')  #满足mask_reshape条件的元素在candidate_scores中将被设置为负无穷

        #得到几个动作的概率值
        pi = F.softmax(candidate_scores, dim=1)
        v = self.critic(h_pooled)
        return pi, v


if __name__ == '__main__':
    print('Go home')