import time

# Output directory for saving checkpoints
out_dir = "out-quotes"
# evaluate the model on val set every 5 intervals, use 40 iterations for each evaluation
eval_interval = 20
eval_iters = 10
# Weights and biases log
wandb_log = False
# Project name for wandb
wandb_project = "quotes"
# Run name for wandb
wandb_run_name = "ft-" + str(time.time())

# fine tune on quotes
dataset = "quotes"

# use the pretrained weights from gpt-2
init_from = "gpt2"

# only save checkpoints if the validation loss improves
always_save_checkpoint = False

# number of word sequences per forward pass
batch_size = 1
# accumulate gradients over 32 iterations before updating
gradient_accumulation_steps = 32
max_iters = 100

# set the learning rate
learning_rate = 3e-5
# to prevent the heavy overfitting, use dropout to deactivate neurons.
dropout = 0.1

# disable the learning rate for finetuning
decay_lr = False