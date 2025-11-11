"""
Main training script for Stage 2 Enhancement with Knowledge Distillation
Usage: python main_train_kd.py --use_kd --teacher_model ../pretrain/s2/model_best_s2.pt \
       --teacher_recompose ../pretrain/s2/model_best_R.pt \
       --teacher_discriminator ../pretrain/s2/model_best_D.pt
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
    
    # Initialize student models
    student_model = model.Model(args, checkpoint)

    # Load stage 1 pretrained weights
    if os.path.basename(os.getcwd()) == 'SDSFusion':
        path = os.path.join(os.getcwd(), 'pretrain/s1/model_best.pt')
    elif os.path.basename(os.getcwd()) == 'enhance_stage2':
        path1 = os.path.dirname(os.getcwd())
        path = os.path.join(path1, 'pretrain/s1/model_best.pt')

    student_model.model.load_state_dict(torch.load(path), strict=False)

    args.model = 'RECOMPOSE'
    student_recomp = model.Model(args, checkpoint)

    args.model = 'DISCRIMINATOR'
    student_dis = model.Model(args, checkpoint)
    args.n_colors = 3

    # Initialize teacher models if KD is enabled
    if args.use_kd:
        print("Loading teacher models...")
        
        # Teacher enhancement model
        args.model = 'DRBN'
        teacher_model = model.Model(args, checkpoint)
        if os.path.exists(args.teacher_model):
            teacher_model.model.load_state_dict(torch.load(args.teacher_model), strict=False)
            print(f"Teacher enhancement model loaded from {args.teacher_model}")
        else:
            print(f"Warning: Teacher enhancement model not found at {args.teacher_model}")
            args.use_kd = False
        
        # Teacher recompose model
        args.model = 'RECOMPOSE'
        teacher_recomp = model.Model(args, checkpoint)
        if os.path.exists(args.teacher_recompose):
            teacher_recomp.model.load_state_dict(torch.load(args.teacher_recompose), strict=False)
            print(f"Teacher recompose model loaded from {args.teacher_recompose}")
        else:
            print(f"Warning: Teacher recompose model not found at {args.teacher_recompose}")
            args.use_kd = False
        
        # Teacher discriminator
        args.model = 'DISCRIMINATOR'
        teacher_dis = model.Model(args, checkpoint)
        if os.path.exists(args.teacher_discriminator):
            teacher_dis.model.load_state_dict(torch.load(args.teacher_discriminator), strict=False)
            print(f"Teacher discriminator loaded from {args.teacher_discriminator}")
        else:
            print(f"Warning: Teacher discriminator not found at {args.teacher_discriminator}")
            args.use_kd = False
    else:
        teacher_model = None
        teacher_recomp = None
        teacher_dis = None

    args.model = 'DRBN'  # Reset model name
    loss_fn = loss.Loss(args, checkpoint) if not args.test_only else None
    
    # Use KD trainer if enabled
    if args.use_kd and teacher_model is not None:
        t = KDTrainer(args, loader, 
                     student_model, teacher_model,
                     student_recomp, teacher_recomp,
                     student_dis, teacher_dis,
                     loss_fn, checkpoint)
        print("Using Knowledge Distillation Trainer for Stage 2")
    else:
        # Fall back to regular trainer
        from trainer_seg_hist_fuse import Trainer
        t = Trainer(args, loader, student_model, student_recomp, student_dis, loss_fn, checkpoint)
        print("Using Regular Trainer for Stage 2")
    
    try:
        while not t.terminate():
            if not args.test_only:
                t.train()
            t.test()
    finally:
        t.close_writer()
        checkpoint.done()

