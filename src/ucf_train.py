import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
import numpy as np
import random

from model import CLIPVAD
from ucf_test import test
from utils.dataset import UCFDataset
from utils.tools import get_prompt_text, get_batch_label, save_best_record
import ucf_option
import os

def CLASM(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = labels / torch.sum(labels, dim=1, keepdim=True)
    labels = labels.to(device)

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(logits[i, 0:lengths[i]], k=int(lengths[i] / 16 + 1), largest=True, dim=0)
        instance_logits = torch.cat([instance_logits, torch.mean(tmp, 0, keepdim=True)], dim=0)

    milloss = -torch.mean(torch.sum(labels * F.log_softmax(instance_logits, dim=1), dim=1), dim=0)
    return milloss

def CLAS2(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = 1 - labels[:, 0].reshape(labels.shape[0])
    labels = labels.to(device)
    logits = torch.sigmoid(logits).reshape(logits.shape[0], logits.shape[1])

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(logits[i, 0:lengths[i]], k=int(lengths[i] / 16 + 1), largest=True)
        tmp = torch.mean(tmp).view(1)
        instance_logits = torch.cat([instance_logits, tmp], dim=0)

    clsloss = F.binary_cross_entropy(instance_logits, labels)
    return clsloss

# 步骤 1: 更新为 LLM2CLIP 友好的详细描述 [cite: 524, 577]
# 这些描述利用了 LLM 的理解能力，比单一单词更具判别力 [cite: 432, 473]
UCF_LABEL_MAP = {
    'Normal': 'A surveillance video showing normal daily activities without any criminal or violent events.',
    'Abuse': 'Acts of physical maltreatment or violence involving one person harming another, often a child or elderly.',
    'Arrest': 'Law enforcement officers or police detaining a suspect and placing them in handcuffs.',
    'Arson': 'The criminal act of deliberately setting fire to property, buildings, or vehicles.',
    'Assault': 'A physical attack where one individual strikes, kicks, or beats another person aggressively.',
    'Burglary': 'Illegally entering a building or house with the intent to commit theft or steal property.',
    'Explosion': 'A sudden and violent release of energy causing a blast, often involving fire, smoke, and debris.',
    'Fighting': 'A physical confrontation between two or more people involving punching, pushing, or scuffling.',
    'RoadAccidents': 'Collisions involving vehicles such as cars, trucks, or motorcycles on streets or highways.',
    'Robbery': 'The act of taking property from a person by using force, threats, or intimidation, often with weapons.',
    'Shooting': 'An incident involving the discharge of a firearm or gun directed at people or objects.',
    'Shoplifting': 'The act of stealing merchandise from a retail store while pretending to be a customer.',
    'Stealing': 'Taking someone else\'s property, such as bags or bicycles, without permission or using force.',
    'Vandalism': 'Deliberate destruction or damage to public or private property, such as graffiti or breaking windows.'
}

def train(model, normal_loader, anomaly_loader, testloader, args, label_map, device):
    if not os.path.exists('model'):
        os.makedirs('model')

    if not os.path.exists('output'):
        os.makedirs('output')

    model.to(device)
    gt = np.load(args.gt_path)
    gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    # optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    optimizer = torch.optim.AdamW([
    {'params': model.text_adapter.parameters(), 'lr': args.lr * 0.1},
    {'params': [p for n, p in model.named_parameters() if 'text_adapter' not in n]}
], lr=args.lr)
    
    scheduler = MultiStepLR(optimizer, args.scheduler_milestones, args.scheduler_rate)
    prompt_text = get_prompt_text(label_map)
    auc_best = 0
    epoch = 0

    if args.use_checkpoint == True:
        checkpoint = torch.load(args.checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        ap_best = checkpoint['ap']
        print("checkpoint info:")
        print("epoch:", epoch+1, " ap:", auc_best)

    # 步骤 2: 提取描述文本列表
    # model(..., text, ...) 现在接收的是这个字符串列表 [cite: 183, 184]
    prompt_text_list = list(UCF_LABEL_MAP.values())

    # 步骤 1: 加载离线生成的静态 LLM 原始特征 (4096维)
    # 确保您已经运行了提取脚本并生成了此文件
    raw_feature_path = "/home/xuchen/Project/VadCLIP-LLM2/ucf_llm_4096.npy"
    if not os.path.exists(raw_feature_path):
        raise FileNotFoundError(f"未找到静态特征文件 {raw_feature_path}，请先运行提取脚本。")
    
    # 将 14 个类别的 4096 维特征加载到显存
    # frozen_raw_features = torch.load(raw_feature_path,weights_only=False).to(device)
    frozen_raw_features_np = np.load(raw_feature_path)
    frozen_raw_features = torch.from_numpy(frozen_raw_features_np).to(device)

    for e in range(args.max_epoch):
        model.train()
        loss_total1 = 0
        loss_total2 = 0
        normal_iter = iter(normal_loader)
        anomaly_iter = iter(anomaly_loader)
        for i in range(min(len(normal_loader), len(anomaly_loader))):
            step = 0
            normal_features, normal_label, normal_lengths = next(normal_iter)
            anomaly_features, anomaly_label, anomaly_lengths = next(anomaly_iter)

            visual_features = torch.cat([normal_features, anomaly_features], dim=0).to(device)
            #text_labels = list(normal_label) + list(anomaly_label)
            feat_lengths = torch.cat([normal_lengths, anomaly_lengths], dim=0).to(device)
            #text_labels = get_batch_label(text_labels, prompt_text, label_map).to(device)

            # 步骤 3: 标签处理
            # 依然需要索引标签来计算 Loss，但不再需要 get_batch_label 转换 token
            raw_labels = normal_label + anomaly_label
            # 生成 one-hot 矩阵用于损失计算 [cite: 183, 219]
            target_labels = torch.zeros(len(raw_labels), len(UCF_LABEL_MAP)).to(device)
            for idx, lab in enumerate(raw_labels):
                class_idx = list(UCF_LABEL_MAP.keys()).index(lab)
                target_labels[idx, class_idx] = 1


            text_features, logits1, logits2 = model(visual_features, None, frozen_raw_features, feat_lengths) 
            #loss1
            loss1 = CLAS2(logits1, target_labels, feat_lengths, device) 
            loss_total1 += loss1.item()
            #loss2
            loss2 = CLASM(logits2, target_labels, feat_lengths, device)
            loss_total2 += loss2.item()
            #loss3
            loss3 = torch.zeros(1).to(device)
            text_feature_normal = text_features[0] / text_features[0].norm(dim=-1, keepdim=True)
            for j in range(1, text_features.shape[0]):
                text_feature_abr = text_features[j] / text_features[j].norm(dim=-1, keepdim=True)
                loss3 += torch.abs(text_feature_normal @ text_feature_abr)
            loss3 = loss3 / 13 * 1e-1

            loss = 0.5*loss1 + 2.0*loss2 + loss3

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += i * normal_loader.batch_size * 2
            if step % 1280 == 0 and step != 0:
                print('epoch: ', e+1, '| step: ', step, '| loss1: ', loss_total1 / (i+1), '| loss2: ', loss_total2 / (i+1), '| loss3: ', loss3.item())
                AUC, AP, MAP = test(model, testloader, args.visual_length, frozen_raw_features, gt, gtsegments, gtlabels, device)

                if AUC > auc_best:
                    auc_best = AUC 
                    checkpoint = {
                        'epoch': e,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'auc': auc_best}
                    torch.save(checkpoint, args.checkpoint_path)
                    torch.save(model.state_dict(), args.model_path)
                    save_best_record(e + 1, step, AUC, AP, MAP, os.path.join(args.output_path))
                
        scheduler.step()
        
        checkpoint = torch.load(args.checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    #torch.backends.cudnn.deterministic = True

if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = ucf_option.parser.parse_args()
    setup_seed(args.seed)

    label_map = dict({'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})

    normal_dataset = UCFDataset(args.visual_length, args.train_list, False, label_map, True)
    normal_loader = DataLoader(normal_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
    anomaly_dataset = UCFDataset(args.visual_length, args.train_list, False, label_map, False)
    anomaly_loader = DataLoader(anomaly_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)

    test_dataset = UCFDataset(args.visual_length, args.test_list, True, label_map)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

    model = CLIPVAD(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head, args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, device)

    train(model, normal_loader, anomaly_loader, test_loader, args, label_map, device)