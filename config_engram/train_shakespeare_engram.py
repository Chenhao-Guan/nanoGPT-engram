# train shakespeare character with mHC and Engram
# 配置参考论文 Section 2.4 (multi-branch architecture) 和 demo 代码

out_dir = 'out-shakespeare-engram-mhc'
eval_interval = 250
log_interval = 10
eval_iters = 200

wandb_log = True
wandb_project = 'engram-nanogpt'
wandb_run_name = 'shakespeare-engram-mhc-v1'

# dataset
dataset = 'shakespeare_char'
gradient_accumulation_steps = 5
batch_size = 12
block_size = 256

# model - 基础模型配置
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.0
bias = False

# mHC (Manifold-Constrained Hyper-Connections) 配置
# 参考: https://arxiv.org/abs/2409.19606
hc_num_streams = 4          # M=4 个并行分支 (论文 Section 2.4)
hc_num_fracs = 1            # frac-connections (默认为1)
hc_disable = False          # 是否禁用 mHC (设为 False 启用)
mhc = True                  # 启用 Manifold-Constrained Hyper-Connections
sinkhorn_iters = 10         # Sinkhorn 迭代次数
sinkhorn_tau = 0.05         # Sinkhorn 温度参数
mhc_h_res_proj = "sinkhorn" # h_res 投影方式
ns_steps = 5                # Newton-Sinkhorn 步数
ns_eps = 1e-7               # Newton-Sinkhorn epsilon
ns_coeffs = (3.0, -3.2, 1.2)  # Newton-Sinkhorn 系数

# Engram 配置 (论文 Section 2)
engram_enabled = True
engram_layer_ids = [1, 4]         # 在第 2 和第 5 层添加 Engram
engram_max_ngram = 3              # 使用 2-gram 和 3-gram
engram_n_head = 4                 # 每个 n-gram 4 个头
engram_embed_dim = 128            # 每个头的嵌入维度
engram_vocab_multiplier = 2       # 词汇表倍数
engram_conv_zero_init = True      # 卷积零初始化（论文推荐）

# adamw optimizer
# Engram 参数将自动使用 5× 学习率
learning_rate = 1e-3
max_iters = 5000
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99

# learning rate decay settings
decay_lr = True
warmup_iters = 100
min_lr = 1e-4
lr_decay_iters = 5000

# system
device = 'cuda'
dtype = 'bfloat16'
compile = True  # use PyTorch 2.0 to compile the model to be faster
