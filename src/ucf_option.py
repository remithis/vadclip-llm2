import argparse

parser = argparse.ArgumentParser(description='VadCLIP')
parser.add_argument('--seed', default=234, type=int)

parser.add_argument('--embed-dim', default=512, type=int) #改
parser.add_argument('--visual-length', default=256, type=int)
parser.add_argument('--visual-width', default=512, type=int) # 改
parser.add_argument('--visual-head', default=16, type=int)#gai
parser.add_argument('--visual-layers', default=2, type=int)
parser.add_argument('--attn-window', default=8, type=int)
parser.add_argument('--prompt-prefix', default=10, type=int)
parser.add_argument('--prompt-postfix', default=10, type=int)
parser.add_argument('--classes-num', default=14, type=int)

parser.add_argument('--max-epoch', default=10, type=int)
parser.add_argument('--model-path', default='/home/xuchen/Project/VadCLIP-LLM2/model/model_ucf_1280.pth') #改
parser.add_argument('--use-checkpoint', default=False, type=bool)
parser.add_argument('--checkpoint-path', default='/home/xuchen/Project/VadCLIP-LLM2/model/checkpoint_ucf_1280.pth')
parser.add_argument('--output-path', default='/home/xuchen/Project/VadCLIP-LLM2/output/ucf_best_record_1280.txt')
parser.add_argument('--batch-size', default=16, type=int)#64ori
parser.add_argument('--train-list', default='/home/xuchen/Project/VadCLIP-LLM2/list/ucf_train.csv')
parser.add_argument('--test-list', default='/home/xuchen/Project/VadCLIP-LLM2/list/ucf_test.csv')
parser.add_argument('--gt-path', default='/home/xuchen/Project/VadCLIP-LLM2/label/gt_ucf.npy')
parser.add_argument('--gt-segment-path', default='/home/xuchen/Project/VadCLIP-LLM2/label/gt_ucf_segment.npy')
parser.add_argument('--gt-label-path', default='/home/xuchen/Project/VadCLIP-LLM2/label/gt_ucf_label.npy')

# parser.add_argument('--lr', default=2e-5)
parser.add_argument('--lr', default=1e-5)



parser.add_argument('--scheduler-rate', default=0.1)
parser.add_argument('--scheduler-milestones', default=[4, 8])
