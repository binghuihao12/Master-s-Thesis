from datetime import datetime
from visdom import Visdom

import plotgant
from mb_agg import *
from agent_utils import eval_actions
from agent_utils import select_action
from models.actor_critic import ActorCritic
from copy import deepcopy
import torch
import time
import torch.nn as nn
import numpy as np
from Params import configs
from validation import validate,validate_my
from permissibleLS  import permissibleLeftShift
import matplotlib.pyplot as plt

device = torch.device(configs.device)

# 记忆单元
class Memory:
    def __init__(self):
        self.adj_mb = []
        self.fea_mb = []
        self.candidate_mb = []
        self.mask_mb = []
        self.a_mb = []
        self.r_mb = []
        self.done_mb = []
        self.logprobs = []

    def clear_memory(self):
        del self.adj_mb[:]
        del self.fea_mb[:]
        del self.candidate_mb[:]
        del self.mask_mb[:]
        del self.a_mb[:]
        del self.r_mb[:]
        del self.done_mb[:]
        del self.logprobs[:]

#PPO近端优化策略
class PPO:
    #初始化参数
    def __init__(self,
                 lr,
                 gamma,
                 k_epochs,
                 eps_clip,
                 n_j,
                 n_m,
                 num_layers,
                 neighbor_pooling_type,
                 input_dim,
                 hidden_dim,
                 num_mlp_layers_feature_extract,
                 num_mlp_layers_actor,
                 hidden_dim_actor,
                 num_mlp_layers_critic,
                 hidden_dim_critic,
                 ):
        self.lr = lr                #学习率
        self.gamma = gamma
        self.eps_clip = eps_clip    #
        self.k_epochs = k_epochs
        # 演员-评论家算法
        self.policy = ActorCritic(n_j=n_j,
                                  n_m=n_m,
                                  num_layers=num_layers,
                                  learn_eps=False,
                                  neighbor_pooling_type=neighbor_pooling_type,
                                  input_dim=input_dim,
                                  hidden_dim=hidden_dim,
                                  num_mlp_layers_feature_extract=num_mlp_layers_feature_extract,
                                  num_mlp_layers_actor=num_mlp_layers_actor,
                                  hidden_dim_actor=hidden_dim_actor,
                                  num_mlp_layers_critic=num_mlp_layers_critic,
                                  hidden_dim_critic=hidden_dim_critic,
                                  device=device)
        self.policy_old = deepcopy(self.policy)

        '''self.policy.load_state_dict(
            torch.load(path='./{}.pth'.format(str(n_j) + '_' + str(n_m) + '_' + str(1) + '_' + str(99))))'''

        self.policy_old.load_state_dict(self.policy.state_dict())
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer,
                                                         step_size=configs.decay_step_size,
                                                         gamma=configs.decay_ratio)

        self.V_loss_2 = nn.MSELoss()

    def update(self, memories, n_tasks, g_pool):

        vloss_coef = configs.vloss_coef
        ploss_coef = configs.ploss_coef
        entloss_coef = configs.entloss_coef

        rewards_all_env = []
        adj_mb_t_all_env = []
        fea_mb_t_all_env = []
        candidate_mb_t_all_env = []
        mask_mb_t_all_env = []
        a_mb_t_all_env = []
        old_logprobs_mb_t_all_env = []

        # store data for all env
        for i in range(len(memories)):
            rewards = []
            discounted_reward = 0       #折扣因子
            for reward, is_terminal in zip(reversed(memories[i].r_mb), reversed(memories[i].done_mb)):
                if is_terminal:
                    discounted_reward = 0
                # 计算累加奖励时把越往后的奖励打个折
                discounted_reward = reward + (self.gamma * discounted_reward)
                rewards.insert(0, discounted_reward)

            #normalizinng the reward，标准化操作，令分布更加规范
            rewards = torch.tensor(rewards, dtype=torch.float).to(device)
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)
            rewards_all_env.append(rewards)

            # process each env data 处理每个环境数据
            # convert liat to tensor 把数据放到tensor中
            adj_mb_t_all_env.append(aggr_obs(torch.stack(memories[i].adj_mb).to(device), n_tasks))
            fea_mb_t = torch.stack(memories[i].fea_mb).to(device)
            fea_mb_t = fea_mb_t.reshape(-1, fea_mb_t.size(-1))
            fea_mb_t_all_env.append(fea_mb_t)
            candidate_mb_t_all_env.append(torch.stack(memories[i].candidate_mb).to(device).squeeze())
            mask_mb_t_all_env.append(torch.stack(memories[i].mask_mb).to(device).squeeze())
            a_mb_t_all_env.append(torch.stack(memories[i].a_mb).to(device).squeeze())
            old_logprobs_mb_t_all_env.append(torch.stack(memories[i].logprobs).to(device).squeeze().detach())

        # get batch argument for net forwarding: mb_g_pool is same for all env 前向网络的批量参数：所有环境的mb_g_pool一致
        mb_g_pool = g_pool_cal(g_pool, torch.stack(memories[0].adj_mb).to(device).shape, n_tasks, device)

        # Optimize policy for K epochs:
        # 利用一次数据进行K次更新，得到新的theta
        for _ in range(self.k_epochs):
            loss_sum = 0
            vloss_sum = 0
            #forward
            #利用太子对数据进行计算
            for i in range(len(memories)):
                pis, vals = self.policy(x=fea_mb_t_all_env[i],
                                        graph_pool=mb_g_pool,
                                        adj=adj_mb_t_all_env[i],
                                        candidate=candidate_mb_t_all_env[i],
                                        mask=mask_mb_t_all_env[i],
                                        padded_nei=None)
                # logprobs = pi_theta
                logprobs, ent_loss = eval_actions(pis.squeeze(), a_mb_t_all_env[i])
                #比值pi_theta/pi_theta_old  [p(theta(at|st))]/[p(thetak(at|st))]
                ratios = torch.exp(logprobs - old_logprobs_mb_t_all_env[i].detach())
                #用于赏罚分明的R(tn)-b,也就是A(thetak(st,at))，模型等级----50级游戏号打10级小怪进行惩罚
                advantages = rewards_all_env[i] - vals.view(-1).detach()
                #计算损失J(theta)
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
                # 价值网络的损失函数，当前时刻的state-value-下一时刻的state-value
                v_loss = self.V_loss_2(vals.squeeze(), rewards_all_env[i])
                #J(thetak)=sum(min([ratio*A],[clip(ratio,1+0.2，1-0.2)*A]))
                p_loss = - torch.min(surr1, surr2).mean()
                ent_loss = - ent_loss.clone()
                # 策略网络的损失函数。此处的loss对应得到就是J(theta)
                loss = vloss_coef * v_loss + ploss_coef * p_loss + entloss_coef * ent_loss
                loss_sum += loss
                vloss_sum += v_loss
            #权重清零
            self.optimizer.zero_grad()
            #backward，反向传播
            loss_sum.mean().backward()
            #update
            self.optimizer.step()

        # Copy new weights into old policy:
        #复制新的theta放进旧的theta再进行数据获取
        self.policy_old.load_state_dict(self.policy.state_dict())
        if configs.decayflag:
            self.scheduler.step()
        return loss_sum.mean().item(), vloss_sum.mean().item()


def main():
    #游戏规则
    #p(at|st),reward由游戏规定
    from JSSP_Env import SJSSP
    envs = [SJSSP(n_j=configs.n_j, n_m=configs.n_m,n_p=configs.n_p) for _ in range(configs.num_envs)]
    
    from uniform_instance_gen import uni_instance_gen
    data_generator = uni_instance_gen

    # 注意此处初始化visdom类
    viz = Visdom()
    viz_loss = 0
    viz_vloss = 0
    viz_reward = 0
    viz_valreward = 0
    viz_valindex = 0
    # 绘制起点
    viz.line([viz_loss], [0.], win="train loss", opts=dict(title='train_loss'))
    viz.line([viz_vloss], [0.], win="train vloss", opts=dict(title='train_vloss'))
    viz.line([viz_reward], [0.], win="train reward", opts=dict(title='train_reward'))
    viz.line([viz_valreward], [0.], win="Val数学动态模型：0418i reward", opts=dict(title='Vali_reward'))

    #此处下载数据，如果是6*6得到的数据shape为(100, 2, 6, 6)，验证集
    dataLoaded = np.load('./DataGen/generatedData' + str(configs.n_j) + '_' + str(configs.n_m) + '_Seed' + str(configs.np_seed_validation) + '.npy')
    vali_data = []
    #把数据全部放到vali.data里
    for i in range(dataLoaded.shape[0]):
        #dataLoaded[0][0], dataLoaded[0][1],dataLoaded[1][0], dataLoaded[1][1]...dataLoaded[99][0], dataLoaded[99][1],
        vali_data.append((dataLoaded[i][0], dataLoaded[i][1]))

    #每次执行设有相同seed值的torch.manual_seed()语句后，各随机函数生成的结果都能和上一次执行torch.manual_seed()语句后生成的结果相同。
    torch.manual_seed(configs.torch_seed)
    if torch.cuda.is_available():
        print("cuda: avaiable")
        torch.cuda.manual_seed_all(configs.torch_seed)
    np.random.seed(configs.np_seed_train)

    #memory保存训练数据---例如2000次游戏数据
    memories = [Memory() for _ in range(configs.num_envs)]

    ppo = PPO(configs.lr, configs.gamma, configs.k_epochs, configs.eps_clip,
              n_j=configs.n_j,
              n_m=configs.n_m,
              num_layers=configs.num_layers,
              neighbor_pooling_type=configs.neighbor_pooling_type,
              input_dim=configs.input_dim,
              hidden_dim=configs.hidden_dim,
              num_mlp_layers_feature_extract=configs.num_mlp_layers_feature_extract,
              num_mlp_layers_actor=configs.num_mlp_layers_actor,
              hidden_dim_actor=configs.hidden_dim_actor,
              num_mlp_layers_critic=configs.num_mlp_layers_critic,
              hidden_dim_critic=configs.hidden_dim_critic)

    g_pool_step = g_pool_cal(graph_pool_type=configs.graph_pool_type,
                             batch_size=torch.Size([1, configs.n_j*configs.n_m, configs.n_j*configs.n_m]),
                             n_nodes=configs.n_j*configs.n_m,
                             device=device)
    # training loop
    log = []
    mylog = []
    validation_log = []
    vali_log_plot = []
    optimal_gaps = []
    optimal_gap = 1
    record = 100000
    # for i_update in range(configs.max_updates):
    # 生成多条环境数据并进行参数更新
    formatted_time = datetime.now().strftime("%d_%H_%M")
    # for i_update in range(1000): #我的---训练次数
    for i_update in range(configs.max_updates):
        t3 = time.time()

        ep_rewards = [0 for _ in range(configs.num_envs)]
        adj_envs = []
        fea_envs = []
        candidate_envs = []
        mask_envs = []

        #env.reset--重新开始玩游戏
        for i, env in enumerate(envs):
            #游戏刚开始的状态数据初始化
            adj, fea, candidate, mask = env.reset(data_generator(n_j=configs.n_j, n_m=configs.n_m, low=configs.low, high=configs.high))
            adj_envs.append(adj)
            fea_envs.append(fea)
            candidate_envs.append(candidate)
            mask_envs.append(mask)
            # ep_rewards[i] = - env.initQuality
            ep_rewards[i] = 0       #LBR
        # rollout the env
        #利用狸猫生成一次环境交互数据-也就是一个调度方案数据
        while True:
            #列表数据
            #应该是state
            fea_tensor_envs = [torch.from_numpy(np.copy(fea)).to(device) for fea in fea_envs]
            adj_tensor_envs = [torch.from_numpy(np.copy(adj)).to(device).to_sparse() for adj in adj_envs]
            candidate_tensor_envs = [torch.from_numpy(np.copy(candidate)).to(device) for candidate in candidate_envs]
            mask_tensor_envs = [torch.from_numpy(np.copy(mask)).to(device) for mask in mask_envs]

            with torch.no_grad():
                action_envs = []
                a_idx_envs = []
                for i in range(configs.num_envs):
                    #policy_old做环境交互，生成数据
                    #pi可能为动作的概率值，_是评论家计算advantage所用的b值
                    pi, _ = ppo.policy_old(x=fea_tensor_envs[i],
                                           graph_pool=g_pool_step,
                                           padded_nei=None,
                                           adj=adj_tensor_envs[i],
                                           candidate=candidate_tensor_envs[i].unsqueeze(0),
                                           mask=mask_tensor_envs[i].unsqueeze(0))
                    action, a_idx = select_action(pi, candidate_envs[i], memories[i])
                    action_envs.append(action)
                    a_idx_envs.append(a_idx)
            # print('action',action)
            adj_envs = []
            fea_envs = []
            candidate_envs = []
            mask_envs = []
            # Saving episode data
            #保存state、action
            for i in range(configs.num_envs):
                memories[i].adj_mb.append(adj_tensor_envs[i])
                memories[i].fea_mb.append(fea_tensor_envs[i])
                memories[i].candidate_mb.append(candidate_tensor_envs[i])
                memories[i].mask_mb.append(mask_tensor_envs[i])
                memories[i].a_mb.append(a_idx_envs[i])

                adj, fea, reward, done, candidate, mask = envs[i].step(action_envs[i].item())
                adj_envs.append(adj)
                fea_envs.append(fea)
                candidate_envs.append(candidate)
                mask_envs.append(mask)
                ep_rewards[i] += reward
                memories[i].r_mb.append(reward)
                memories[i].done_mb.append(done)
            if envs[0].done():
                break
        for j in range(configs.num_envs):
            ep_rewards[j] -= envs[j].posRewards

        #利用memories数据进行参数theta的更新---太子的事情--将狸猫生成的一次交互数据给太子进行多次迭代更新
        loss, v_loss = ppo.update(memories, configs.n_j*configs.n_m, configs.graph_pool_type)


        #旧的数据清空，重新取数据
        for memory in memories:
            memory.clear_memory()
        mean_rewards_all_env = sum(ep_rewards) / len(ep_rewards)

        # 此处自己加的，令奖励取反方向
        mylog.append([i_update, mean_rewards_all_env,v_loss,loss])
        log.append([i_update, -mean_rewards_all_env])

        viz_reward = -mean_rewards_all_env
        viz_loss = loss
        viz_vloss = v_loss
        # 绘制epoch以及对应的测试集损失loss
        viz.line([viz_loss], [i_update], win="train loss", update='append')  # win是必须的
        viz.line([viz_vloss], [i_update], win="train vloss", update='append')  # win是必须的
        viz.line([viz_reward], [i_update], win="train reward", update='append')  # win是必须的

        # if (i_update + 1) % 100 == 0:
        if (i_update + 1) % 20 == 0:

            file_writing_obj = open('./Genfile/' + 'log_' + str(configs.n_j) + '_' + str(configs.n_m) + '_' +formatted_time+ '.txt', 'w')
            file_writing_obj.write(str(log))

        # log results  打印结果
        # print('Episode {}\t Last reward: {:.2f}\t Mean_Vloss: {:.8f}\t Mean_loss:{:.8f}'.format(
        # print('Episode {}\t Mean_rewards: {:.2f}\t Mean_Vloss: {:.8f}\t Mean_loss:{:.8f}'.format(
        print('数据批次 {}\t 总环境奖励均值: {:.2f}\t PPO中Vloss均值: {:.8f}\t PPO中loss均值:{:.8f}'.format(
            i_update + 1, mean_rewards_all_env, v_loss,loss))
        
        # validate and save use mean performance
        # 验证集
        t4 = time.time()
        if (i_update + 1) % 20 == 0:


            # 此处vali_data一直不变，假设为n个工况，只有ppo的参数在变。
            # validate(vali_data, ppo.policy)返回一个n维的array，代表每个工况的总奖励，
            # 取均值负数代表此刻的ppo对于这n个工况的表现评价，因为是相对于理想的总等待增加时间，所以越小越好，但最后会稳定在一个数值，为现实最优解
            vali_result = - validate(vali_data, ppo.policy).mean()
            validation_log.append(vali_result)
            if vali_result < record:
                torch.save(ppo.policy.state_dict(), './MyNetwork/{}.pth'.format(
                    str(configs.n_j) + '_' + str(configs.n_m) + '_' + str(configs.low) + '_' + str(configs.high)))

                record = vali_result
            print('The validation quality is:', vali_result)
            file_writing_obj1 = open(
                './Genfile/' + 'vali_' + str(configs.n_j) + '_' + str(configs.n_m) + '_' +formatted_time+ '.txt', 'w')
            file_writing_obj1.write(str(validation_log))

            viz_valreward = vali_result
            viz_valindex = viz_valindex+1
            viz.line([viz_valreward], [viz_valindex], win="Vali reward", update='append')
            vali_log_plot.append([viz_valindex, viz_valreward])
        t5 = time.time()

    print('Training_time:', t4 - t3)
    print('Validation_time:', t5 - t4)
    # print(mylog)
    plotmylog(mylog,vali_log_plot)
    # plotvalilog(vali_log_plot)

def plotmylog(mylog,vali_log_plot):
    mylog = np.array(mylog)
    stride = 10
    Iternum = mylog[:,0].reshape(-1, stride).mean(axis=-1)
    # reward = mylog[:,1].reshape(-1, stride).mean(axis=-1)
    Vloss = mylog[:,2].reshape(-1, stride).mean(axis=-1)
    loss = mylog[:,3].reshape(-1, stride).mean(axis=-1)
    # 创建一个图形窗口和子图
    fig, axes = plt.subplots(nrows=1, ncols=3)

    # axes[1, 0].plot(Iternum, reward)
    axes[0,1].plot(Iternum, Vloss)
    axes[0,0].plot(Iternum, loss)

    # axes[1, 0].set_title('reward')
    axes[0, 1].set_title('Vloss')
    axes[0, 0].set_title('loss')
    axes[0, 2].set_title('vali_reward')

    # 以下记录vali
    vali_log_plot = np.array(vali_log_plot)
    index = vali_log_plot[:, 0]
    val_reward = vali_log_plot[:, 1]

    axes[0,2].plot(index, val_reward)

    # 调整子图之间的间距
    plt.tight_layout()
    # plt.show()

    formatted_time = datetime.now().strftime("%d_%H_%M")
    filename = './Genfile/fig_'+str(configs.n_j) + '_' + str(configs.n_m)+ '__'  + formatted_time +'.png'
    plt.savefig(filename)

    # plt.close()


# def plotvalilog(vali_log_plot):
#     mylog = np.array(vali_log_plot)
#     stride = 10
#     index = mylog[:,0].reshape(-1, stride).mean(axis=-1)
#     val_reward = mylog[:,1].reshape(-1, stride).mean(axis=-1)
#
#     plt.plot(index,val_reward)
#
#     # 调整子图之间的间距
#     plt.tight_layout()
#     # plt.show()
#
#     formatted_time = datetime.now().strftime("%d_%H_%M")
#     filename = './Genfile/val_fig_'+str(configs.n_j) + '_' + str(configs.n_m)+ '__'  + formatted_time +'.png'
#     plt.savefig(filename)

    # plt.close()

def usenet():
    # 使用训练好的网络参数文件解决问题
    from JSSP_Env import SJSSP
    from uniform_instance_gen import uni_instance_gen
    import time

    # 创建网络用来使用
    ppo = PPO(configs.lr, configs.gamma, configs.k_epochs, configs.eps_clip,
              n_j=configs.n_j,
              n_m=configs.n_m,
              num_layers=configs.num_layers,
              neighbor_pooling_type=configs.neighbor_pooling_type,
              input_dim=configs.input_dim,
              hidden_dim=configs.hidden_dim,
              num_mlp_layers_feature_extract=configs.num_mlp_layers_feature_extract,
              num_mlp_layers_actor=configs.num_mlp_layers_actor,
              hidden_dim_actor=configs.hidden_dim_actor,
              num_mlp_layers_critic=configs.num_mlp_layers_critic,
              hidden_dim_critic=configs.hidden_dim_critic)
    # 直接加载

    ppo.policy.load_state_dict(torch.load(
        './MyNetwork/{}.pth'.format(str(configs.n_j) + '_' + str(configs.n_m) + '_' + str(configs.low) + '_' + str(configs.high)),
        map_location=device))

    n_j = 10
    n_m = 5
    configs.n_j = n_j
    configs.n_m = n_m
    # n_p = random.sample([i for i in range(1, 10)], n_m)
    # 先设置成全4，代表每个阶段并行机的个数--特殊的并行机制，每个阶段都一致
    # n_p = [2, 1, 3]  # (**)
    n_p = [4]*n_m
    # n_p = [1,1,1]
    low = 45
    high = 50
    SEED = 10
    np.random.seed(SEED)
    env = SJSSP(n_j=n_j, n_m=n_m, n_p=n_p)  # (**)

    '''arr = np.ones(3)
    idces = np.where(arr == -1)
    print(len(idces[0]))'''

    # rollout env random action
    t1 = time.time()
    data = uni_instance_gen(n_j=n_j, n_m=n_m, low=low, high=high)       #此处随机生成对应的duringtime，如果修改为炼钢，那么需要在手动对第一列时间进行修改
    print('Dur')
    print(data[0])
    print('Mach')
    print(data[-1])
    # print()

    # start time of operations on machines
    # print('data[0].transpose()---------',data[0].transpose())
    mchsStartTimes = -configs.high * np.ones_like(data[0].transpose(), dtype=np.int32)
    # Ops ID on machines
    opIDsOnMchs = -n_j * np.ones_like(data[0].transpose(), dtype=np.int32)
    opIDsOn_para = -max(n_p) * np.ones_like(data[0].transpose(), dtype=np.int32)  # 记录操作的并行线id(**)

    # random rollout to test
    # count = 0
    g_pool_step = g_pool_cal(graph_pool_type=configs.graph_pool_type,
                             batch_size=torch.Size([1, n_j * n_m, n_j * n_m]),
                             n_nodes=n_j *n_m,
                             device=device)

    adj, fea, candidate, mask = env.reset(data)
    # fea_torch = torch.from_numpy(np.copy(fea)).to(device)
    # adj_torch = torch.from_numpy(np.copy(adj)).to(device).to_sparse()
    # candidate_torch =torch.from_numpy(np.copy(candidate)).to(device)
    # mask_torch =torch.from_numpy(np.copy(mask)).to(device)

    # fea_tensor_envs = []
    # adj_tensor_envs = []
    # candidate_tensor_envs = []
    # mask_tensor_envs = []

    rewards = []
    flags = []
    memory = Memory()
    # ts = []
    while True:
        fea_torch = torch.from_numpy(np.copy(fea)).to(device)
        adj_torch = torch.from_numpy(np.copy(adj)).to(device).to_sparse()
        candidate_torch = torch.from_numpy(np.copy(candidate)).to(device)
        mask_torch = torch.from_numpy(np.copy(mask)).to(device)
        # 此处是ppo中copy过来的动作选择
        # policy_old做环境交互，生成数据
        # pi可能为动作的概率值，_是评论家计算advantage所用的b值
        pi, _ = ppo.policy(x=fea_torch ,
                           graph_pool=g_pool_step,
                           padded_nei=None,
                           adj=adj_torch ,
                           candidate=candidate_torch.unsqueeze(0) ,
                           mask=mask_torch.unsqueeze(0) )
        action_tensor, a_idx = select_action(pi, candidate_torch, memory)
        print("action:",action_tensor)
        # 将CUDA张量移动到CPU上
        action_cpu = action_tensor.cpu()

        # 将CPU张量转换成numpy格式
        action_np = action_cpu.numpy()

        # 此处的a是随机选择
        # action = np.random.choice(omega[np.where(mask == 0)])
        # print(action)

        # d=np.take(data[-1], action)
        mch_a = np.take(data[-1], action_np) - 1
        # 找到本动作所处阶段的流水线数目
        n_p_a = n_p[mch_a]
        # print(mch_a)
        # print('action:', action)
        # t3 = time.time()
        # self.adj, fea, reward, self.done(), self.omega, self.mask
        adj, fea, reward, done, candidate, mask = env.step(action_np)
        # t4 = time.time()
        # ts.append(t4 - t3)
        # jobRdyTime_a, mchRdyTime_a = calJobAndMchRdyTimeOfa(a=action, mchMat=data[-1], durMat=data[0], mchsStartTimes=mchsStartTimes, opIDsOnMchs=opIDsOnMchs)
        # print('mchRdyTime_a:', mchRdyTime_a)
        # startTime_a, flag = permissibleLeftShift(a=action_np, durMat=data[0].astype(np.single), mchMat=data[-1],
        #                                          mchsStartTimes=mchsStartTimes, opIDsOnMchs=opIDsOnMchs,
        #                                          opIDsOn_para=opIDsOn_para, n_p=n_p_a)
        # flags.append(flag)
        # print('startTime_a:', startTime_a)
        # print('mchsStartTimes\n', mchsStartTimes)
        # print('NOOOOOOOOOOOOO' if not np.array_equal(env.mchsStartTimes, mchsStartTimes) else '\n')
        # 我的注释掉了
        # print('opIDsOnMchs\n', opIDsOnMchs)
        # print('LBs\n', env.LBs)

        rewards.append(reward)
        # print('ET after action:\n', env.LBs)
        # print()

        if env.done():
            print('opIDsOnMchs\n',env.opIDsOnMchs)
            # print('LBs\n', env.LBs)
            break
    t2 = time.time()
    print(t2 - t1)
    # print(sum(ts))
    # print(np.sum(opIDsOnMchs // n_m, axis=1))
    # print(np.where(mchsStartTimes == mchsStartTimes.max()))
    # print(opIDsOnMchs[np.where(mchsStartTimes == mchsStartTimes.max())])
    # print(mchsStartTimes.max() + np.take(data[0], opIDsOnMchs[np.where(mchsStartTimes == mchsStartTimes.max())]))
    # np.save('sol', opIDsOnMchs // n_m)
    # np.save('jobSequence', opIDsOnMchs)
    # np.save('testData', data)
    # print(mchsStartTimes)
    durAlongMchs = np.take(data[0], env.opIDsOnMchs)
    mchsEndTimes = env.mchsStartTimes + durAlongMchs
    print('mchsStartTimes\n', env.mchsStartTimes)
    print('mchsEndTimes\n', mchsEndTimes)
    # print('opIDsOnMchs\n',env.opIDsOnMchs)
    print('opIDsOn_para\n', env.opIDsOn_para)
    print('Cmax:', mchsEndTimes.max())
    # 画甘特图--先注释
    # plotgant.figdata4SP(env.opIDsOnMchs, env.mchsStartTimes, mchsEndTimes, env.opIDsOn_para, n_j, n_m, n_p)

def steelSP():
    # 使用训练好的网络参数文件解决问题
    from JSSP_Env import SJSSP
    from uniform_instance_gen import uni_instance_gen
    import time

    # 创建网络用来使用
    ppo = PPO(configs.lr, configs.gamma, configs.k_epochs, configs.eps_clip,
              n_j=configs.n_j,
              n_m=configs.n_m,
              num_layers=configs.num_layers,
              neighbor_pooling_type=configs.neighbor_pooling_type,
              input_dim=configs.input_dim,
              hidden_dim=configs.hidden_dim,
              num_mlp_layers_feature_extract=configs.num_mlp_layers_feature_extract,
              num_mlp_layers_actor=configs.num_mlp_layers_actor,
              hidden_dim_actor=configs.hidden_dim_actor,
              num_mlp_layers_critic=configs.num_mlp_layers_critic,
              hidden_dim_critic=configs.hidden_dim_critic)
    # 直接加载

    ppo.policy.load_state_dict(torch.load(
        './MyNetwork/{}.pth'.format(str(configs.n_j) + '_' + str(configs.n_m) + '_' + str(configs.low) + '_' + str(configs.high)),
        map_location=device))

    n_j = 10
    n_m = 5         #除连铸外为3道工序,倒序给各工序的工件号
    # n_p = [3,2,4,3,2,n_j]
    n_p = [4]*(n_j-1)+[n_j]
    print(n_p)

    low = 40
    high = 50
    SEED = 10
    np.random.seed(SEED)

    '''arr = np.ones(3)
    idces = np.where(arr == -1)
    print(len(idces[0]))'''

    t1 = time.time()
    data = uni_instance_gen(n_j=n_j, n_m=n_m, low=low, high=high)  # 此处随机生成对应的duringtime，如果修改为炼钢，那么需要在手动对第一列时间进行修改
    print('Dur')
    print(data[0])
    print('Mach')
    print(data[-1])

    ### 修改during时间，使其形成倒序，并把连铸时间手动加上
    # 修改data[0]为原来的倒序
    during = data[0]
    # 连铸时间--顺序对应于每个工件
    lianzhutime = [10,10,10,10,10,10]
    lianzhutime = [5, 30, 5, 20, 5, 30]
    lianzhutime = [30]*n_j

    # 反转正序的加工时间为正序
    for item in during:
        templen = int(len(item) / 2)
        for j in range(templen):
            temp = item[j]
            item[j] = item[len(item) - 1 - j]
            item[len(item) - 1 - j] = temp

    # 反转各个阶段并行机器的个数
    templen = int(len(n_p)/ 2)
    for j in range(templen):
        temp = n_p[j]
        n_p[j] = n_p[len(n_p)- 1 - j]
        n_p[len(n_p)- 1 - j] = temp
    print("n_p",n_p)

    # 把反转后的第一列加工时间，也就是正序最后一阶段，连铸阶段的加工时间改为连铸时间
    for i in range(len(during)):
        temptime = 0
        for j in range(i,len(during)-1):  # 第一个虚拟阶段的时间为连铸时间排序在她之后的和，比如第一个连铸工件在虚拟阶段的加工时间为所有工件连铸时间的和
            temptime += lianzhutime[j]
            # print(j, temptime)
        during[i][0] = temptime  # 设置每一行的第一列全为10---代表每个工件的第一道工序-连铸的就绪时间
        # during[len(during)-1-i][0] = 10*i      #设置每一行的第一列全为10---代表每个工件的第一道工序-连铸的就绪时间
                                #不同时间代表该工序后的开始顺序，也就是连铸顺序
    print(data)

    # 以下开始用转换顺序后的混合流水车间进行调度决策
    env = SJSSP(n_j=n_j, n_m=n_m, n_p=n_p)  # (**)

    mchsStartTimes = -configs.high * np.ones_like(data[0].transpose(), dtype=np.int32)
    opIDsOnMchs = -n_j * np.ones_like(data[0].transpose(), dtype=np.int32)
    opIDsOn_para = -max(n_p) * np.ones_like(data[0].transpose(), dtype=np.int32)  # 记录操作的并行线id(**)
    g_pool_step = g_pool_cal(graph_pool_type=configs.graph_pool_type,
                             batch_size=torch.Size([1, n_j * n_m, n_j * n_m]),
                             n_nodes=n_j * n_m,
                             device=device)

    adj, fea, candidate, mask = env.reset(data)
    rewards = []
    flags = []
    memory = Memory()
    while True:
        fea_torch = torch.from_numpy(np.copy(fea)).to(device)
        adj_torch = torch.from_numpy(np.copy(adj)).to(device).to_sparse()
        candidate_torch = torch.from_numpy(np.copy(candidate)).to(device)
        mask_torch = torch.from_numpy(np.copy(mask)).to(device)
        # 此处是ppo中copy过来的动作选择
        # policy_old做环境交互，生成数据
        # pi可能为动作的概率值，_是评论家计算advantage所用的b值
        pi, _ = ppo.policy(x=fea_torch,
                           graph_pool=g_pool_step,
                           padded_nei=None,
                           adj=adj_torch,
                           candidate=candidate_torch.unsqueeze(0),
                           mask=mask_torch.unsqueeze(0))
        action_tensor, a_idx = select_action(pi, candidate_torch, memory)
        # print("action:", action_tensor)
        # 将CUDA张量移动到CPU上
        action_cpu = action_tensor.cpu()

        # 将CPU张量转换成numpy格式
        action_np = action_cpu.numpy()

        # 此处的a是随机选择
        # action = np.random.choice(omega[np.where(mask == 0)])
        # print(action)

        # d=np.take(data[-1], action)
        mch_a = np.take(data[-1], action_np) - 1
        # 找到本动作所处阶段的流水线数目
        n_p_a = n_p[mch_a]
        # print(mch_a)
        # print('action:', action_np)
        # t3 = time.time()
        # self.adj, fea, reward, self.done(), self.omega, self.mask
        adj, fea, reward, done, candidate, mask = env.step(action_np)
        # t4 = time.time()
        # ts.append(t4 - t3)
        # jobRdyTime_a, mchRdyTime_a = calJobAndMchRdyTimeOfa(a=action, mchMat=data[-1], durMat=data[0], mchsStartTimes=mchsStartTimes, opIDsOnMchs=opIDsOnMchs)
        # print('mchRdyTime_a:', mchRdyTime_a)
        startTime_a, flag = permissibleLeftShift(a=action_np, durMat=data[0].astype(np.single), mchMat=data[-1],
                                                 mchsStartTimes=mchsStartTimes, opIDsOnMchs=opIDsOnMchs,
                                                 opIDsOn_para=opIDsOn_para, n_p=n_p_a)
        flags.append(flag)
        # print('startTime_a:', startTime_a)
        # print('mchsStartTimes\n', mchsStartTimes)
        # print('NOOOOOOOOOOOOO' if not np.array_equal(env.mchsStartTimes, mchsStartTimes) else '\n')
        # 我的注释掉了
        # print('opIDsOnMchs\n', opIDsOnMchs)
        # print('LBs\n', env.LBs)

        rewards.append(reward)
        # print('ET after action:\n', env.LBs)
        # print()

        if env.done():
            # print('opIDsOnMchs\n', opIDsOnMchs)
            # print('LBs\n', env.LBs)
            break
    t2 = time.time()
    print("time_RL:",t2 - t1)

    durAlongMchs = np.take(data[0], opIDsOnMchs)
    mchsEndTimes = mchsStartTimes + durAlongMchs

    # 以下是决策结果整理
    print('mchsStartTimes\n', mchsStartTimes)
    print('mchsEndTimes\n', mchsEndTimes)
    print('opIDsOn_para\n', env.opIDsOn_para)
    print('opIDsOnMchs\n',env.opIDsOnMchs)

    # 以下是倒序决策的流水车间的甘特图结果
    plotgant.figdata4SP(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para, n_j, n_m, n_p)

    # 开始修正时间块为正序
    zeropoint = mchsEndTimes.max()
    # print("z：",zeropoint)
    for i in range(n_m):    #遍历行
        for j in range(n_j):    #遍历列
            temptime1 = abs(mchsStartTimes[i][j]-zeropoint)
            temptime2 = abs(mchsEndTimes[i][j] - zeropoint)
            mchsEndTimes[i][j] = temptime1
            mchsStartTimes[i][j] = temptime2

    # 把连铸阶段的终止时间设置为开始时间+该工件的连铸加工时间
    lanzhuaction = opIDsOnMchs[0]
    # print("lanzhuaction:",lanzhuaction)     #把连铸阶段的action提取出来
    for index in range(n_j):
        item = lanzhuaction[index]          #遍历连铸阶段的动作
        for i in range(n_j):                #找到该动作对应的工件，并对对应的结束时间进行修改
            if item == i*n_m:
                mchsEndTimes[0][index] = mchsStartTimes[0][index] + lianzhutime[i]

    # 得到正序决策的最大完工时间
    print('Cmax:', mchsEndTimes.max())

    plotgant.figdata4Steel(opIDsOnMchs,mchsStartTimes,mchsEndTimes,opIDsOn_para,n_j,n_m,n_p)



if __name__ == '__main__':
    # total1 = time.time()
    main()        #此处为训练网络的函数，根据输入的工况生成网络参数文件
    # total2 = time.time()

    # print("------查看当前训练的参数文件--------")
    # content = torch.load('./{}.pth'.format(
    #     str(configs.n_j) + '_' + str(configs.n_m) + '_' + str(configs.low) + '_' + str(configs.high)))
    # print(content.keys())  # keys()

    # usenet()        # 使用训练好的参数文件解决问题
    # steelSP()  # 炼钢调度-倒序决策

    # mylog = [[0,10,10,10],[0,15,15,15],[0,20,20,20],[0,30,30,30]]
    # plotmylog(mylog)

