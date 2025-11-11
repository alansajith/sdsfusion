"""
Knowledge Distillation Trainer for Stage 1 Enhancement
Implements teacher-student training framework for coarse enhancement
"""

import os
import sys
from decimal import Decimal

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utility
import torch.nn as nn
import torch
from tqdm import tqdm
import pytorch_ssim
import torchvision
from PIL import Image

from hrseg.hrseg_model import create_hrnet
from loss.myloss import hist_loss
from kd_loss import PixelWiseKDLoss, FeatureDistillationLoss, CombinedKDLoss

import torch.optim as optim
import torch.nn.functional as F

from model.D_Net import Discriminator as D_Net
from model.D_Net import calculate_loss_D, calculate_loss_G


def pad_to_divisible_by_8(tensor):
    _, _, h, w = tensor.shape
    pad_h = (8 - (h % 8)) % 8
    pad_w = (8 - (w % 8)) % 8
    padding = (0, pad_w, 0, pad_h)  # (left, right, top, bottom)
    padded_tensor = F.pad(tensor, padding, mode='constant', value=0)
    return padded_tensor, (h, w)


def tensor_save_rgbimage(tensor, filename, cuda=False):
    if cuda:
        img = tensor.clone().cpu().clamp(0, 255).numpy()
    else:
        img = tensor.clone().clamp(0, 255).numpy()
    img = img.transpose(1, 2, 0).astype('uint8')
    img = Image.fromarray(img)
    img.save(filename)


class vgg_v2(nn.Module):
    def __init__(self, vgg_model):
        super(vgg_v2, self).__init__()
        self.vgg_layers = vgg_model.features
        self.layer_name_mapping = {
            '1': "relu1_1",
            '3': "relu1_2",
            '6': "relu2_1",
            '8': "relu2_2"
        }

    def forward(self, x):
        output = []
        for name, module in self.vgg_layers._modules.items():
            x = module(x)
            if name in self.layer_name_mapping:
                output.append(x)
        return output


def vgg_loss(vgg, img, gt):
    mse = nn.MSELoss(reduction='mean')
    img_vgg = vgg(img)
    gt_vgg = vgg(gt)

    return mse(img_vgg[0], gt_vgg[0]) + 0.6 * mse(img_vgg[1], gt_vgg[1]) + 0.4 * mse(img_vgg[2], gt_vgg[2]) + 0.2 * mse(
        img_vgg[3], gt_vgg[3])


def vgg_init(vgg_loc):
    vgg_model = torchvision.models.vgg16(pretrained=False).cuda()
    vgg_model.load_state_dict(torch.load(vgg_loc))
    trainable(vgg_model, False)

    return vgg_model


def trainable(net, trainable):
    for para in net.parameters():
        para.requires_grad = trainable


class KDTrainer():
    """
    Knowledge Distillation Trainer for Stage 1
    Uses a pretrained teacher model to guide student training
    """
    def __init__(self, args, loader, student_model, teacher_model, my_loss, ckp, adv=False):
        self.args = args
        self.scale = args.scale

        self.ckp = ckp
        self.loader_train = loader.loader_train
        self.loader_test = loader.loader_test
        self.loader_test_unpaired = loader.loader_test_unpaired
        
        self.student = student_model
        self.teacher = teacher_model
        
        # Freeze teacher model
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False
        
        self.loss = my_loss

        # Knowledge Distillation Loss
        if args.kd_type == 'pixelwise':
            self.kd_loss = PixelWiseKDLoss(temperature=args.kd_temperature, alpha=args.kd_alpha)
        elif args.kd_type == 'feature':
            self.kd_loss = FeatureDistillationLoss(loss_type='mse')
        elif args.kd_type == 'combined':
            self.kd_loss = CombinedKDLoss(
                temperature=args.kd_temperature,
                alpha=args.kd_alpha,
                beta=args.kd_beta,
                gamma=args.kd_gamma,
                use_kd=True,
                use_feature=True,
                use_attention=args.use_attention_kd if hasattr(args, 'use_attention_kd') else False,
                use_structural=args.use_structural_kd if hasattr(args, 'use_structural_kd') else False
            )
        else:
            self.kd_loss = PixelWiseKDLoss(temperature=args.kd_temperature, alpha=args.kd_alpha)

        "adv"
        self.adv = adv

        self.optimizer = utility.make_optimizer(args, self.student)
        self.scheduler = utility.make_scheduler(args, self.optimizer)

        if self.args.load != '.':
            self.optimizer.load_state_dict(
                torch.load(os.path.join(ckp.dir, 'optimizer.pt'))
            )
            for _ in range(len(ckp.log)): 
                self.scheduler.step()

        self.error_last = 1e8

    def train(self):
        self.scheduler.step()
        self.loss.step()
        epoch = self.scheduler.last_epoch + 1
        lr = self.scheduler.get_lr()[0]

        self.ckp.write_log(
            '[Epoch {}]\tLearning rate: {:.2e}'.format(epoch, Decimal(lr))
        )
        self.loss.start_log()

        self.student.train()
        self.teacher.eval()

        timer_data, timer_model = utility.timer(), utility.timer()
        criterion_ssim = pytorch_ssim.SSIM(window_size=11)
        criterion_mse = nn.MSELoss(reduction='mean')

        'define seg model'
        seg_model = create_hrnet().cuda()
        seg_model.eval()

        "define discriminator and its optimizer"
        if self.adv:
            model_D = D_Net().cuda()
            optimizer_D = optim.Adam(model_D.parameters(), lr=float(lr/1000), betas=(0.9, 0.999), eps=1e-8)

        for batch, (lr_img, hr, _, idx_scale) in enumerate(self.loader_train):
            lr_img, hr = self.prepare(lr_img, hr)

            timer_data.hold()
            timer_model.tic()

            self.optimizer.zero_grad()

            lr_img = lr_img / 255.0
            hr = hr / 255.0

            [b, c, h, w] = hr.shape

            # Student forward pass
            res_g3_s1, res_g3_s2, res_g3_s4, feat_g3_s1, feat_g3_s2, feat_g3_s4 = self.student.forward_1(lr_img, 3)

            'use seg_model'
            seg_map, seg_orin, seg_fea = seg_model(res_g3_s1)

            phr1_student, phr2_student, phr4_student = self.student.forward_2(
                lr_img, res_g3_s1, res_g3_s2, res_g3_s4, feat_g3_s1, feat_g3_s2, feat_g3_s4, seg_orin, seg_fea
            )

            # Teacher forward pass (no gradients)
            with torch.no_grad():
                res_g3_s1_t, res_g3_s2_t, res_g3_s4_t, feat_g3_s1_t, feat_g3_s2_t, feat_g3_s4_t = self.teacher.forward_1(lr_img, 3)
                seg_map_t, seg_orin_t, seg_fea_t = seg_model(res_g3_s1_t)
                phr1_teacher, phr2_teacher, phr4_teacher = self.teacher.forward_2(
                    lr_img, res_g3_s1_t, res_g3_s2_t, res_g3_s4_t, feat_g3_s1_t, feat_g3_s2_t, feat_g3_s4_t, seg_orin_t, seg_fea_t
                )

            # Downsample ground truth
            hr4 = hr[:, :, 0::4, 0::4]
            hr2 = hr[:, :, 0::2, 0::2]
            hr1 = hr

            'use seg_model'
            seg_map, seg_orin, seg_fea = seg_model(phr1_student)

            # Task loss (reconstruction)
            hist_loss_ = hist_loss(seg_map, phr1_student, hr1, gpu_id='cuda')
            rect_loss = criterion_ssim(phr1_student, hr1) + criterion_ssim(phr2_student, hr2) + criterion_ssim(phr4_student, hr4)

            # Knowledge Distillation Loss
            if self.args.kd_type == 'combined':
                student_features = [feat_g3_s1, feat_g3_s2, feat_g3_s4]
                teacher_features = [feat_g3_s1_t, feat_g3_s2_t, feat_g3_s4_t]
                kd_loss_val, kd_loss_dict = self.kd_loss(
                    phr1_student, phr1_teacher,
                    student_features, teacher_features
                )
            else:
                if self.args.kd_type == 'feature':
                    student_features = [feat_g3_s1, feat_g3_s2, feat_g3_s4]
                    teacher_features = [feat_g3_s1_t, feat_g3_s2_t, feat_g3_s4_t]
                    kd_loss_val = self.kd_loss(student_features, teacher_features)
                else:
                    kd_loss_val = self.kd_loss(phr1_student, phr1_teacher)
                kd_loss_dict = {'kd_loss': kd_loss_val.item()}

            if self.adv:
                loss_D = calculate_loss_D(model_D, hr1, phr1_student, seg_map)

                optimizer_D.zero_grad()
                loss_D.backward(retain_graph=True)
                optimizer_D.step()

                loss_G = calculate_loss_G(model_D, hr1, phr1_student, seg_map)

                # Combined loss: task loss + KD loss + adversarial loss
                full_loss = rect_loss + hist_loss_ + self.args.kd_lambda * kd_loss_val + 0.1 * loss_G
                
                self.optimizer.zero_grad()
                full_loss.backward()
                self.optimizer.step()

            else:
                # Combined loss: task loss + KD loss
                full_loss = rect_loss + hist_loss_ + self.args.kd_lambda * kd_loss_val
                
                # Always train when using KD - skip threshold can be problematic
                full_loss.backward()
                self.optimizer.step()

            timer_model.hold()

            if (batch + 1) % self.args.print_every == 0:
                if self.adv:
                    self.ckp.write_log('[{}/{}]\tFull: {:.4f}\tRect: {:.4f}\tHist: {:.4f}\tKD: {:.4f}\tD: {:.4f}\tG: {:.4f}\t{:.1f}+{:.1f}s'.format(
                        (batch + 1) * self.args.batch_size,
                        len(self.loader_train.dataset),
                        full_loss.item(),
                        rect_loss.item(),
                        hist_loss_.item(),
                        kd_loss_dict.get('kd_loss', 0),
                        loss_D.item(),
                        loss_G.item(),
                        timer_model.release(),
                        timer_data.release()))
                else:
                    log_msg = '[{}/{}]\tFull: {:.4f}\tRect: {:.4f}\tHist: {:.4f}\tKD: {:.4f}\t{:.1f}+{:.1f}s'.format(
                        (batch + 1) * self.args.batch_size,
                        len(self.loader_train.dataset),
                        full_loss.item(),
                        rect_loss.item(),
                        hist_loss_.item(),
                        kd_loss_dict.get('kd_loss', 0),
                        timer_model.release(),
                        timer_data.release())
                    
                    # Add additional KD loss components if using combined loss
                    if 'feature_loss' in kd_loss_dict:
                        log_msg += '\tFeat: {:.4f}'.format(kd_loss_dict['feature_loss'])
                    if 'attention_loss' in kd_loss_dict:
                        log_msg += '\tAttn: {:.4f}'.format(kd_loss_dict['attention_loss'])
                    
                    self.ckp.write_log(log_msg)

            timer_data.tic()

        self.loss.end_log(len(self.loader_train))
        self.error_last = self.loss.log[-1, -1]

    def test_paired(self):
        epoch = self.scheduler.last_epoch + 1
        self.ckp.write_log('\nEvaluation:')
        self.ckp.add_log(torch.zeros(1, len(self.scale)))
        self.student.eval()

        'define seg model'
        seg_model = create_hrnet().cuda()
        seg_model.eval()

        timer_test = utility.timer()
        with torch.no_grad():
            for idx_scale, scale in enumerate(self.scale):
                eval_acc = 0
                eval_psnr = 0
                self.loader_test.dataset.set_scale(idx_scale)
                tqdm_test = tqdm(self.loader_test, ncols=80)

                for idx_img, (lr_img, hr, filename, _) in enumerate(tqdm_test):
                    filename = filename[0]
                    no_eval = (hr.nelement() == 1)
                    if not no_eval:
                        lr_img, hr = self.prepare(lr_img, hr)
                    else:
                        lr_img, = self.prepare(lr_img)
                    
                    lr_img, original_size = pad_to_divisible_by_8(lr_img)
                    lr_img = lr_img / 255.0
                    if not no_eval:
                        hr = hr / 255.0
                    [b, c, h, w] = lr_img.shape

                    res_g3_s1, res_g3_s2, res_g3_s4, feat_g3_s1, feat_g3_s2, feat_g3_s4 = self.student.forward_1(lr_img, 3)

                    'use seg_model'
                    seg_map, seg_orin, seg_fea = seg_model(res_g3_s1)

                    phr1, phr2, phr4 = self.student.forward_2(lr_img, res_g3_s1, res_g3_s2, res_g3_s4, feat_g3_s1, feat_g3_s2,
                                                            feat_g3_s4, seg_orin, seg_fea)

                    phr = utility.quantize(phr1 * 255, self.args.rgb_range)
                    lr_img = utility.quantize(lr_img * 255, self.args.rgb_range)
                    
                    if not no_eval:
                        hr = utility.quantize(hr * 255, self.args.rgb_range)
                        psnr = utility.calc_psnr(
                            phr, hr, scale, self.args.rgb_range,
                            benchmark=self.loader_test.dataset.benchmark)
                        eval_psnr += psnr

                    save_list = [lr_img, phr, lr_img]
                    if self.args.save_results:
                        self.ckp.save_unpaired_results(filename, save_list, original_size)

                self.ckp.log[-1, idx_scale] = eval_psnr / len(self.loader_test)
                best = self.ckp.log.max(0)
                self.ckp.write_log(
                    '[{} x{}]\tPSNR: {:.3f} (Best: {:.3f} @epoch {})'.format(
                        self.args.data_test,
                        scale,
                        self.ckp.log[-1, idx_scale],
                        best[0][idx_scale],
                        best[1][idx_scale] + 1
                    )
                )

        self.ckp.write_log(
            'Total time: {:.2f}s\n'.format(timer_test.toc()), refresh=True
        )
        print('Average time: {:.3f}s\n'.format(timer_test.toc()/len(self.loader_test)))
        
        # Save checkpoint after evaluation
        if not self.args.test_only:
            self.ckp.save(self, epoch, is_best=(best[1][0] + 1 == epoch))

    def test_unpaired(self):
        seg_model = create_hrnet().cuda()
        seg_model.eval()
        timer_test = utility.timer()
        with torch.no_grad():
            for idx_scale, scale in enumerate(self.scale):
                self.loader_test_unpaired.dataset.set_scale(idx_scale)
                tqdm_test = tqdm(self.loader_test_unpaired, ncols=80)
                for idx_img, (lr_img, filename, _) in enumerate(tqdm_test):
                    filename = filename[0]
                    lr_img, = self.prepare(lr_img)
                    lr_img, original_size = pad_to_divisible_by_8(lr_img)
                    lr_img = lr_img / 255.0
                    [b, c, h, w] = lr_img.shape
                    res_g3_s1, res_g3_s2, res_g3_s4, feat_g3_s1, feat_g3_s2, feat_g3_s4 = self.student.forward_1(lr_img, 3)
                    seg_map, seg_orin, seg_fea = seg_model(res_g3_s1)
                    phr1, phr2, phr4 = self.student.forward_2(lr_img, res_g3_s1, res_g3_s2, res_g3_s4, feat_g3_s1, feat_g3_s2,
                                                            feat_g3_s4, seg_orin, seg_fea)
                    phr = utility.quantize(phr1 * 255, self.args.rgb_range)
                    lr_img = utility.quantize(lr_img * 255, self.args.rgb_range)

                    save_list = [lr_img, phr, lr_img]
                    self.ckp.save_unpaired_results(filename, save_list, original_size)

        self.ckp.write_log(
            'Total time: {:.2f}s\n'.format(timer_test.toc()), refresh=True
        )

    def prepare(self, *args):
        device = torch.device('cpu' if self.args.cpu else 'cuda')

        def _prepare(tensor):
            if self.args.precision == 'half': 
                tensor = tensor.half()
            return tensor.to(device)

        return [_prepare(a) for a in args]

    def terminate(self):
        if self.args.test_only:
            self.test_unpaired()
            return True
        else:
            epoch = self.scheduler.last_epoch + 1
            return epoch >= self.args.epochs

