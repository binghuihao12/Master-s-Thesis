from torch.distributions.categorical import Categorical


def select_action(p, cadidate, memory):
    dist = Categorical(p.squeeze())  #按照给定的概率分布进行采样
    s = dist.sample()  #根据概率得到具体那个操作的序列号
    if memory is not None: memory.logprobs.append(dist.log_prob(s))
    return cadidate[s], s


# evaluate the actions---entropy：熵
def eval_actions(p, actions):
    softmax_dist = Categorical(p)       #利用给定的概率分布进行采样
    ret = softmax_dist.log_prob(actions).reshape(-1)
    entropy = softmax_dist.entropy().mean()
    return ret, entropy


# select action method for test
def greedy_select_action(p, candidate):
    _, index = p.squeeze().max(0)
    action = candidate[index]
    return action


# select action method for test
def sample_select_action(p, candidate):
    dist = Categorical(p.squeeze())
    s = dist.sample()
    return candidate[s]
