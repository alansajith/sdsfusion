"""
Main training script for Stage 1 Enhancement with Knowledge Distillation
Usage: python main_train_kd.py --use_kd --teacher_model ../pretrain/s1/model_best.pt
"""

import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Specify GPU

import torch
import utility
import data
import model
import loss
from option import args
from trainer_kd import KDTrainer
import warnings
warnings.filterwarnings("ignore", category=UserWarning)


torch.manual_seed(args.seed)
checkpoint = utility.checkpoint(args)

if checkpoint.ok:
    loader = data.Data(args)

    # Initialize student model
    student_model = model.Model(args, checkpoint)
    
    # Initialize teacher model
    if args.use_kd:
        print("Loading teacher model from:", args.teacher_model)
        teacher_model = model.Model(args, checkpoint)
        
        # Load teacher weights
        if os.path.exists(args.teacher_model):
            teacher_model.model.load_state_dict(torch.load(args.teacher_model), strict=False)
            print("Teacher model loaded successfully!")
        else:
            print("Warning: Teacher model not found. Training without KD...")
            args.use_kd = False
    else:
        teacher_model = None

    args.n_colors = 3

    loss_fn = loss.Loss(args, checkpoint) if not args.test_only else None
    
    # Use KD trainer if enabled
    if args.use_kd and teacher_model is not None:
        t = KDTrainer(args, loader, student_model, teacher_model, loss_fn, checkpoint, adv=False)
        print("Using Knowledge Distillation Trainer")
    else:
        # Fall back to regular trainer
        from trainer_seg_hist_fuse import Trainer
        t = Trainer(args, loader, student_model, loss_fn, checkpoint, adv=False)
        print("Using Regular Trainer")
    
    while not t.terminate():
        if not args.test_only:
            t.train()
        t.test_paired()

    checkpoint.done()

