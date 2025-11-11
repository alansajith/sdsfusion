import torch
import os
import utility
import data
import model
import loss
from option import args
from trainer_seg_hist_fuse_test import Trainer
from collections import OrderedDict

torch.manual_seed(args.seed)
checkpoint = utility.checkpoint(args)

def remap_state_dict(state_dict):
    """Remap checkpoint keys from 'ufuser.' to 'MFSM.'"""
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        # Replace 'ufuser.' with 'MFSM.'
        if k.startswith('ufuser.'):
            name = k.replace('ufuser.', 'MFSM.')
            new_state_dict[name] = v
        else:
            new_state_dict[k] = v
    return new_state_dict

if checkpoint.ok:
    loader = data.Data(args)

    if os.path.basename(os.getcwd()) == 'SDSFusion':
        path = os.path.join(os.getcwd(),'pretrain/s2')
    elif os.path.basename(os.getcwd()) == 'enhance_stage2':
        path1 = os.path.dirname(os.getcwd())
        path = os.path.join(path1,'pretrain/s2')

    # Load main model with key remapping
    my_model = model.Model(args, checkpoint)
    state_dict = torch.load(os.path.join(path,'model_best_s2.pt'))
    my_model.model.load_state_dict(remap_state_dict(state_dict))

    # Load recompose model with key remapping
    args.model = 'RECOMPOSE'
    my_recomp = model.Model(args, checkpoint)
    state_dict_recomp = torch.load(os.path.join(path,'model_best_R.pt'))
    my_recomp.model.load_state_dict(remap_state_dict(state_dict_recomp))
    
    # Load discriminator model with key remapping
    args.model = 'DISCRIMINATOR'
    my_dis = model.Model(args, checkpoint)
    state_dict_dis = torch.load(os.path.join(path,'model_best_D.pt'))
    my_dis.model.load_state_dict(remap_state_dict(state_dict_dis))

    args.n_colors = 3

    loss = loss.Loss(args, checkpoint) if not args.test_only else None
    t = Trainer(args, loader, my_model, my_recomp, my_dis, loss, checkpoint)
    while not t.terminate():
        t.test()

    checkpoint.done()
