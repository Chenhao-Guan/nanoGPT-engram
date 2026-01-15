# train a miniature character-level shakespeare model
# good for debugging and playing on macbooks and such

out_dir = 'out-shakespeare-char'
eval_interval = 250 # keep frequent because we'll overfit
eval_iters = 200
log_interval = 10 # don't print too too often

# we expect to overfit on this small dataset, so only save when val improves
always_save_checkpoint = False

wandb_log = False # override via command line if you like
wandb_project = 'shakespeare-char'
wandb_run_name = 'mini-gpt'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256 # context of up to 256 previous characters

# baby GPT model :)
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2
bias = True

# mHC configuration (optional, can be disabled)
hc_num_streams = 4          # M=4 个并行分支
hc_num_fracs = 1
hc_disable = True           # 设为 True 禁用 mHC (标准 Transformer)
mhc = False
sinkhorn_iters = 10
sinkhorn_tau = 0.05
mhc_h_res_proj = "sinkhorn"
ns_steps = 5
ns_eps = 1e-7
ns_coeffs = (3.0, -3.2, 1.2)

# Engram 配置 (禁用)
engram_enabled = False
engram_layer_ids = []
engram_max_ngram = 3
engram_n_head = 4
engram_embed_dim = 128
engram_vocab_multiplier = 2
engram_conv_zero_init = True

learning_rate = 1e-3 # with baby networks can afford to go a bit higher
max_iters = 5000
lr_decay_iters = 5000 # make equal to max_iters usually
min_lr = 1e-4 # learning_rate / 10 usually
beta2 = 0.99 # make a bit bigger because number of tokens per iter is small
weight_decay = 1e-1
beta1 = 0.9

warmup_iters = 100 # not super necessary potentially
decay_lr = True

# system
device = 'cpu'  # run on cpu only
dtype = 'float32'
compile = False # do not torch compile the model
