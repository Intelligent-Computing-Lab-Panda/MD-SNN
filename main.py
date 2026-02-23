from __future__ import print_function

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F
import argparse
from datetime import datetime
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

import distiller
import load_settings
from load_settings import generate_dataloader, seed_all
from distiller import Distiller
from data_loader import build_ncaltech

parser = argparse.ArgumentParser(description='MD-SNN: Membrane-aware Distillation on Quantized SNN')
parser.add_argument('--data', type=str, help='dataset (CIFAR10 / CIFAR100 / TinyImagenet / ncaltech101)')
parser.add_argument('--paper_setting', type=str, help='original / student / qamd')
parser.add_argument('--model_depth', type=int, help='18 for CIFAR10/100, 34 for TinyImagenet')
parser.add_argument('--loss', type=str, default='CLK', help='loss function for qamd (CLK / CLM / CL)')
parser.add_argument('--epochs', type=int, default=200, help='number of total epochs to run')
parser.add_argument('--batch_size', type=int, default=256, help='mini-batch size (default: 256)')
parser.add_argument('--lr', type=float, default=0.1, help='initial learning rate')
parser.add_argument('--momentum', type=float, default=0.9, help='momentum')
parser.add_argument('--weight_decay', type=float, default=5e-4, help='weight decay')
parser.add_argument('--bits', type=int, default=8, help='Quantization bits for weights and membrane potentials')
parser.add_argument('--time_window', type=int, help='Time window (number of timesteps)')
parser.add_argument('--seed', type=int, help='Random seed')
parser.add_argument('--local-rank', type=int, default=-1, help='node rank for distributed training')
parser.add_argument('--data_path', type=str, default='./data', help='path to dataset')
parser.add_argument('--save_path', type=str, default='./checkpoints', help='path to save checkpoints')
parser.add_argument('--teacher_path', type=str, default=None, help='path to pretrained teacher checkpoint')
args = parser.parse_args()

if args.seed is not None:
    seed_all(args.seed)
    cudnn.deterministic = True

num_gpus = torch.cuda.device_count()
if torch.cuda.device_count() >= 1 and args.local_rank == 0:
    print("Let's use", num_gpus, "GPUs!")
use_cuda = torch.cuda.is_available()
torch.distributed.init_process_group(backend='nccl')
torch.cuda.set_device(args.local_rank)

# ---------- Data Loading ----------
if args.data == 'CIFAR10':
    transform_train = transforms.Compose([
        transforms.Pad(4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    trainset = torchvision.datasets.CIFAR10(root=args.data_path, train=True, download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size // num_gpus, shuffle=False, num_workers=4, pin_memory=True, sampler=DistributedSampler(trainset))
    testset = torchvision.datasets.CIFAR10(root=args.data_path, train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size // num_gpus, shuffle=False, num_workers=4, pin_memory=True)

elif args.data == 'CIFAR100':
    transform_train = transforms.Compose([
        transforms.Pad(4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32),
        transforms.ToTensor(),
        transforms.Normalize(np.array([125.3, 123.0, 113.9]) / 255.0,
                             np.array([63.0, 62.1, 66.7]) / 255.0)
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(np.array([125.3, 123.0, 113.9]) / 255.0,
                             np.array([63.0, 62.1, 66.7]) / 255.0),
    ])
    trainset = torchvision.datasets.CIFAR100(root=args.data_path, train=True, download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size // num_gpus, shuffle=False, num_workers=4, pin_memory=True, sampler=DistributedSampler(trainset))
    testset = torchvision.datasets.CIFAR100(root=args.data_path, train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size // num_gpus, shuffle=False, num_workers=4, pin_memory=True)

elif args.data == 'TinyImagenet':
    BASE_DIR = os.path.join(args.data_path, 'tiny-imagenet-200')
    TRAIN_DIR = os.path.join(BASE_DIR, 'train')
    VALID_DIR = os.path.join(BASE_DIR, 'val')

    transform_train = transforms.Compose([
        transforms.RandomRotation(20),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.4802, 0.4481, 0.3975], [0.2302, 0.2265, 0.2262]),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.4802, 0.4481, 0.3975], [0.2302, 0.2265, 0.2262]),
    ])

    trainloader = generate_dataloader(args, num_gpus, TRAIN_DIR, "train", transform=transform_train)
    testloader = generate_dataloader(args, num_gpus, VALID_DIR, "val", transform=transform_test)

elif args.data == 'ncaltech101':
    trainset, testset = build_ncaltech()
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size // num_gpus, shuffle=False, num_workers=4, pin_memory=True, sampler=DistributedSampler(trainset))
    testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size // num_gpus, shuffle=False, num_workers=4, pin_memory=True)

# ---------- Model ----------
if args.paper_setting == 'qamd':
    t_net, s_net, args = load_settings.load_paper_settings(args)
    d_net = distiller.Distiller(args, t_net, s_net)
else:
    _, s_net, args = load_settings.load_paper_settings(args)

if args.paper_setting == 'qamd' and args.local_rank == 0:
    print('the number of teacher model parameters: {}'.format(sum([p.data.nelement() for p in t_net.parameters()])))
    print('the number of student model parameters: {}'.format(sum([p.data.nelement() for p in s_net.parameters()])))
elif args.local_rank == 0:
    print('the number of model parameters: {}'.format(sum([p.data.nelement() for p in s_net.parameters()])))

if use_cuda:
    if args.paper_setting == 'qamd':
        d_net.cuda()
        s_net.cuda()
        t_net.cuda()
        d_net = torch.nn.parallel.DistributedDataParallel(d_net, device_ids=[args.local_rank])

        # Load pretrained teacher checkpoint
        assert args.teacher_path is not None, "Must provide --teacher_path for qamd setting"
        map_location = {'cuda:%d' % 0: 'cuda:%d' % args.local_rank}
        state = torch.load(args.teacher_path, map_location=map_location)
        t_net.load_state_dict({k.replace('module.', ''): v for k, v in state['model_state_dict'].items()})
    else:
        s_net.cuda()
        s_net = torch.nn.parallel.DistributedDataParallel(s_net, device_ids=[args.local_rank])

criterion_CE = nn.CrossEntropyLoss(reduction='mean')
optimizer = optim.SGD([{'params': s_net.parameters(), 'initial_lr': args.lr}],
                      lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
train_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0, last_epoch=-1)

# Logit distillation temperature (Eq. 9)
if args.data == "ncaltech101" or args.data == "TinyImagenet":
    T_s = T_t = 20
else:
    T_s = T_t = 6

# Loss coefficients (Eq. 7): alpha, beta, gamma
al = 1
be = 3
ga = 1


# ---------- Training ----------
def train_with_distill(d_net, epoch):
    epoch_start_time = time.time()
    if args.local_rank == 0:
        print('\nDistillation epoch: %d' % epoch)

    d_net.train()
    d_net.module.s_net.train()
    d_net.module.t_net.eval()

    train_loss = 0
    correct = 0
    total = 0

    global optimizer
    for batch_idx, (inputs, targets) in enumerate(tqdm(trainloader)):
        if use_cuda:
            if args.data == "ncaltech101":
                inputs = inputs.permute(1, 0, 2, 3, 4).float()
            inputs, targets = inputs.cuda(args.local_rank), targets.cuda(args.local_rank)
        batch_size = inputs.shape[0]

        s_outputs, t_outputs, loss_distill = d_net(inputs)
        loss_CE = criterion_CE(s_outputs, targets)

        logit_loss = nn.KLDivLoss()(F.log_softmax(s_outputs / T_s, dim=1),
                                    F.softmax(t_outputs / T_t, dim=1)) * (T_s * T_t)

        if args.loss == 'CLK':
            loss = loss_CE * al + logit_loss * be + loss_distill * ga
        elif args.loss == 'CLM':
            loss = loss_CE * al + logit_loss * be + loss_distill.sum() / batch_size / 1000 / args.time_window
        elif args.loss == 'CL':
            loss = loss_CE * al + logit_loss * be

        _, predicted = torch.max(s_outputs.data, 1)
        total += targets.size(0)
        correct += predicted.eq(targets.data).cpu().sum().float().item()

        train_loss += loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        b_idx = batch_idx

    if args.local_rank == 0:
        print('Train \t Time Taken: %.2f sec \t LR: %.6f' % (time.time() - epoch_start_time, optimizer.param_groups[0]['lr']))
        print('Loss: %.3f | Acc: %.3f%% (%d/%d)' % (train_loss / (b_idx + 1), 100. * correct / total, correct, total))

    return train_loss / (b_idx + 1)


def train_student(s_net, epoch):
    epoch_start_time = time.time()
    if args.local_rank == 0:
        print('\nTraining epoch: %d' % epoch)

    s_net.train()

    train_loss = 0
    correct = 0
    total = 0

    global optimizer
    for batch_idx, (inputs, targets) in enumerate(tqdm(trainloader)):
        if use_cuda:
            if args.data == "ncaltech101":
                inputs = inputs.permute(1, 0, 2, 3, 4).float()
            inputs, targets = inputs.cuda(), targets.cuda()
        optimizer.zero_grad()

        s_outputs = s_net(inputs)
        loss = criterion_CE(s_outputs, targets)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        _, predicted = torch.max(s_outputs.data, 1)
        total += targets.size(0)
        correct += predicted.eq(targets.data).cpu().sum().float().item()

        b_idx = batch_idx

    if args.local_rank == 0:
        print('Train \t Time Taken: %.2f sec \t LR: %.6f' % (time.time() - epoch_start_time, optimizer.param_groups[0]['lr']))
        print('Loss: %.3f | Acc: %.3f%% (%d/%d)' % (train_loss / (b_idx + 1), 100. * correct / total, correct, total))

    return train_loss / (b_idx + 1)


@torch.no_grad()
def test(net):
    epoch_start_time = time.time()
    net.eval()
    test_loss = 0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(tqdm(testloader)):
        if use_cuda:
            if args.data == "ncaltech101":
                inputs = inputs.permute(1, 0, 2, 3, 4).float()
            inputs, targets = inputs.cuda(args.local_rank), targets.cuda(args.local_rank)
        outputs = net(inputs)
        loss = criterion_CE(outputs, targets)

        test_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += targets.size(0)
        correct += predicted.eq(targets.data).cpu().sum().float()
        b_idx = batch_idx

    if args.local_rank == 0:
        print('Test \t Time Taken: %.2f sec' % (time.time() - epoch_start_time))
        print('Loss: %.3f | Acc: %.3f%% (%d/%d)' % (test_loss / (b_idx + 1), 100. * correct / total, correct, total))
    return test_loss / (b_idx + 1), correct / total


# ---------- Checkpoint & Training Loop ----------
TIME_NOW = datetime.now().strftime('%A_%d_%B_%Y_%Hh_%Mm_%Ss')
if args.paper_setting == 'original':
    checkpoint_path = os.path.join(args.save_path, 'checkpoint', str(args.data), str(args.paper_setting),
                                   'ResNet-' + str(args.model_depth), str(args.batch_size), str(args.lr),
                                   'Time-' + str(args.time_window), 'Seed-' + str(args.seed), TIME_NOW)
elif args.paper_setting == 'student':
    checkpoint_path = os.path.join(args.save_path, 'checkpoint', str(args.data), str(args.paper_setting),
                                   'ResNet-' + str(args.model_depth), str(args.batch_size), str(args.lr),
                                   'Time-' + str(args.time_window), 'Bit-' + str(args.bits),
                                   'Seed-' + str(args.seed), TIME_NOW)
else:
    checkpoint_path = os.path.join(args.save_path, 'checkpoint', str(args.data), str(args.paper_setting),
                                   'ResNet-' + str(args.model_depth), str(args.batch_size), str(args.lr),
                                   'Time-' + str(args.time_window), 'LogitTem-' + str(T_s),
                                   'Bit-' + str(args.bits), 'Seed-' + str(args.seed),
                                   'Loss-' + str(args.loss), TIME_NOW)

if args.local_rank == 0:
    if not os.path.exists(checkpoint_path):
        os.makedirs(checkpoint_path)
    checkpoint_path = os.path.join(checkpoint_path, '{net}-{epoch}-{type}.pth')

best_acc = 0.0

for epoch in range(args.epochs):
    if args.paper_setting == 'qamd':
        train_loss = train_with_distill(d_net, epoch)
    else:
        train_loss = train_student(s_net, epoch)

    train_scheduler.step()
    test_loss, accuracy = test(s_net)

    accuracy = accuracy.to('cpu').numpy()

    if epoch > (args.epochs - 20) and best_acc < accuracy and args.local_rank == 0:
        torch.save({
            'epoch': epoch,
            'model_state_dict': s_net.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, checkpoint_path.format(net=args.paper_setting, epoch=epoch, type='best'))
        best_acc = accuracy
    elif epoch >= (args.epochs - 20) and args.local_rank == 0:
        torch.save({
            'epoch': epoch,
            'model_state_dict': s_net.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, checkpoint_path.format(net=args.paper_setting, epoch=epoch, type='regular'))
    elif (not epoch % 15) and (epoch < 180) and args.local_rank == 0:
        torch.save({
            'epoch': epoch,
            'model_state_dict': s_net.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, checkpoint_path.format(net=args.paper_setting, epoch=epoch, type='regular'))
