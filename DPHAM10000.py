import argparse
import torch
import torch.nn as nn

import torchvision.models as models

from rdp_accountant import get_privacy_spent,compute_rdp,get_sigma,get_sigma_list,get_sigma_Auto,get_sigma_Autos
from dp_optimizer import get_dp_optimizer

import os
import pandas as pd
import torch
import torch.utils.data as data
from collections import Counter
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
from glob import glob
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split,StratifiedShuffleSplit

from algorithm.SDD_DPSGD import SDD_DPSGD
from algorithm.DPSGD import DPSGD
from algorithm.AutoDPSGD_L import AutoDPSGD_L
from algorithm.AutoDPSGD_S import AutoDPSGD_S


base_skin_dir = os.path.join('./data/HAM10000/')
imageid_path_dict = {os.path.splitext(os.path.basename(x))[0]: x
                     for x in glob(os.path.join(base_skin_dir, '*', '*.jpg'))}
class SkinDataset(data.Dataset):
    def __init__(self, df, transform):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        X = Image.open(self.df['path'][index])
        y = torch.tensor(int(self.df['cell_type_idx'][index]))

        if self.transform:
            X = self.transform(X)

        return X, y
def plot_class_distribution(df):
    """
    绘制给定 DataFrame 的类别分布柱状图。
    :param df: 包含类别信息的 Pandas DataFrame。
    :param dataset_name: 数据集的名称（用于标题）。
    """
    class_counts = df["cell_type_idx"].value_counts().sort_index()
    labels = class_counts.index.tolist()
    counts = class_counts.values.tolist()
    #print(labels)
    plt.figure(figsize=(10, 8))
    plt.bar(labels, counts, color="skyblue")


    plt.xlabel("Class",fontsize=18)
    plt.ylabel("Count",fontsize=18)
    #plt.title(f"{dataset_name} class", fontsize=16)
    plt.xticks(labels)
    for i, count in enumerate(counts):
        plt.text(i, count + 10, str(count), ha="center",fontsize=14)
    plt.tick_params(axis='both', labelsize=16)
    plot_filename = "HAM10000_distribution.png"
    plt.savefig(plot_filename)
    plt.show()

def getSkinDataset(batch_size):
    seed = 42
    lesion_type_dict = {
        'nv': 'Melanocytic nevi',
        'mel': 'dermatofibroma',
        'bkl': 'Benign keratosis-like lesions ',
        'bcc': 'Basal cell carcinoma',
        'akiec': 'Actinic keratoses',
        'vasc': 'Vascular lesions',
        'df': 'Dermatofibroma'
    }
    tile_df = pd.read_csv(os.path.join(base_skin_dir, 'HAM10000_metadata.csv'))
    tile_df['path'] = tile_df['image_id'].map(imageid_path_dict.get)
    tile_df['cell_type'] = tile_df['dx'].map(lesion_type_dict.get)
    tile_df['cell_type_idx'] = pd.Categorical(tile_df['cell_type']).codes

    tile_df[['cell_type_idx', 'cell_type']].sort_values('cell_type_idx').drop_duplicates()

    train_df, test_df = train_test_split(tile_df, test_size=0.2,random_state=seed)
    #validation_df, test_df = train_test_split(test_df, test_size=0.5)


    train_df = train_df.reset_index()
    test_df = test_df.reset_index()

    kwargs = {'num_workers': 10, 'pin_memory': True}
    ###### DataSet ######
    composed = transforms.Compose([transforms.RandomHorizontalFlip(),
                                   transforms.RandomVerticalFlip(),
                                   transforms.CenterCrop(256),
                                   transforms.RandomCrop(224),
                                   transforms.ToTensor(),
                                   transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    training_set = SkinDataset(train_df, transform=composed)
    training_generator = torch.utils.data.DataLoader(training_set, batch_size=batch_size, shuffle=True, **kwargs)

    test_set = SkinDataset(test_df, transform=composed)
    test_generator = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=True, **kwargs)

    dataset = SkinDataset(tile_df, transform=composed)

    return training_generator,test_generator,training_set,test_set,dataset


def getSkinDatasetBalanced(batch_size):
    seed = 42
    lesion_type_dict = {
        'nv': 'Melanocytic nevi',
        'mel': 'Melanoma',
        'bkl': 'Benign keratosis-like lesions ',
        'bcc': 'Basal cell carcinoma',
        'akiec': 'Actinic keratoses',
        'vasc': 'Vascular lesions',
        'df': 'Dermatofibroma'
    }
    base_skin_dir = os.path.join('./data/HAM10000/')
    imageid_path_dict = {os.path.splitext(os.path.basename(x))[0]: x
                         for x in glob(os.path.join(base_skin_dir, '*', '*.jpg'))}
    tile_df = pd.read_csv(os.path.join(base_skin_dir, 'HAM10000_metadata.csv'))
    tile_df['path'] = tile_df['image_id'].map(imageid_path_dict.get)
    tile_df['cell_type'] = tile_df['dx'].map(lesion_type_dict.get)
    tile_df['cell_type_idx'] = pd.Categorical(tile_df['cell_type']).codes

    tile_df[['cell_type_idx', 'cell_type']].sort_values('cell_type_idx').drop_duplicates()


    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    for train_index, test_index in sss.split(tile_df, tile_df['cell_type_idx']):
        train_df = tile_df.iloc[train_index].reset_index(drop=True)
        test_df = tile_df.iloc[test_index].reset_index(drop=True)

    kwargs = {'num_workers': 10, 'pin_memory': True}
    ###### DataSet ######
    composed = transforms.Compose([transforms.RandomHorizontalFlip(),
                                   transforms.RandomVerticalFlip(),
                                   transforms.CenterCrop(256),
                                   transforms.RandomCrop(224),
                                   transforms.ToTensor(),
                                   transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    training_set = SkinDataset(train_df, transform=composed)
    training_generator = data.DataLoader(training_set, batch_size=batch_size, shuffle=True, **kwargs)

    test_set = SkinDataset(test_df, transform=composed)
    test_generator = data.DataLoader(test_set, batch_size=128, shuffle=True, **kwargs)

    dataset = SkinDataset(tile_df, transform=composed)

    """plot_class_distribution(train_df, "train")
    plot_class_distribution(test_df, "test")"""


    return training_generator, test_generator, training_set, test_set, dataset


def DPHAM10000(args):
    best_acc=0
    print('===================================================================================================')
    print('===================================================================================================')
    print('===================================================================================================')
    print('==> Preparing data..')
    ## preparing data for training && testing

    batch_size = args.batch_size


    train_loader,val_loader,training_set,test_set,_=getSkinDatasetBalanced(batch_size)


    n_training = len(training_set)
    n_test = len(test_set)
    print('# of training examples: ', n_training, '# of testing examples: ', n_test)


    noise_multiplier_list = []


    sampling_prob = (args.batch_size / n_training)
    steps = int(args.n_epoch / sampling_prob)
    print(steps)
    print(sampling_prob)



    if(args.sigma==None and args.eps!=None):


        if(args.Method =='SDD-DPSGD'):
            sigma,eps = get_sigma_list(float(sampling_prob), steps, args.eps,  args.delta,args.R ,args.qR, args.numOfstep)
        elif(args.Method =='Auto-DPSGD-S'):
            args.qR = 1.
            sigma, eps = get_sigma_Autos(float(sampling_prob), steps, args.eps, args.delta, args.R, args.qR,
                                        args.numOfstep)
        elif(args.Method == 'Auto-DPSGD-L'):
            sigma, eps = get_sigma_Auto(float(sampling_prob), steps, args.eps, args.delta)
        else:
            sigma, eps = get_sigma(float(sampling_prob), steps, args.eps, args.delta)

        noise_multiplier = sigma

    elif(args.sigma!=None and args.eps==None):
        max_order = 64
        orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, max_order + 1))
        rdp = steps * compute_rdp(sampling_prob, args.sigma, 1, orders)
        eps, _, opt_order = get_privacy_spent(orders, rdp, target_delta=args.delta)
        noise_multiplier = args.sigma
    else:
        print("give eps, or sigma only")

    if(args.private):
        print('noise scale: ', noise_multiplier, 'privacy guarantee: ', eps)

    print('\n==> Strat training')


    net = models.resnet50(pretrained=True) #models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    net.fc = nn.Linear(in_features=2048, out_features=7)
    net.cuda()
    num_params = 0
    for p in net.parameters():
        num_params += p.numel()

    weights = [0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2]


    class_weights = torch.FloatTensor(weights).cuda()


    if(args.private):
        criterion = nn.CrossEntropyLoss(weight=class_weights,reduction='sum')
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)


    if(args.Method == 'DPSGD'):
        trainer = DPSGD(args)
        optimizer = get_dp_optimizer('SGD', args.lr, args.clip, noise_multiplier, noise_multiplier_list,args.batch_size,
                                     1,net)
        trainer.train(net, train_loader, val_loader, optimizer, criterion, args)
    elif(args.Method == 'SDD-DPSGD'):
        optimizer = get_dp_optimizer('SGD', args.lr, args.clip, noise_multiplier, noise_multiplier_list,
                                     args.batch_size,1, net)
        trainer = SDD_DPSGD(args)
        print("yes")
        trainer.train(net, train_loader, val_loader, optimizer, criterion, args.R , args.qR , args.a, args)

        trainer.train(net, train_loader, val_loader, optimizer, criterion, args.R, args.qR, args)
    elif (args.Method == 'Auto-DPSGD-L'):
        optimizer = get_dp_optimizer('SGD', args.lr, args.clip, noise_multiplier, noise_multiplier_list,
                                     args.batch_size, 1, net)
        trainer = AutoDPSGD_L(args)

        trainer.train(net, train_loader, val_loader, optimizer, criterion, args)
    elif (args.Method == 'Auto-DPSGD-S'):
        optimizer = get_dp_optimizer('SGD', args.lr, args.clip, noise_multiplier, noise_multiplier_list,
                                     args.batch_size, 1, net)
        args.qR = 1.0
        trainer = AutoDPSGD_S(args)
        trainer.train(net, train_loader, val_loader, optimizer, criterion, args.R, args.qR, args)
    else:
        print("Algorithm dose not exist")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Differentially Private learning with DP-SGD')

    ## general arguments
    parser.add_argument('--dataset',default='HAM10000',type=str)
    parser.add_argument('--Method', default='SDD-DPSGD')
    parser.add_argument('--weight_decay', default=0, type=float)

    parser.add_argument('--n_epoch', default=50, type=int, help='total number of epochs')
    parser.add_argument('--lr', default=1e-3, type=float, help='base learning rate (default=0.1)')
    parser.add_argument('--momentum', default=0.9, type=float, help='value of momentum')

    ## arguments for learning with differential privacy
    parser.add_argument('--private', default=True, help='enable differential privacy')
    parser.add_argument('--clip', default=20, type=float, help='gradient clipping bound')
    parser.add_argument('--eps', default=3.0, type=float, help='privacy parameter epsilon')
    parser.add_argument('--delta', default=1e-3, type=float, help='desired delta')
    parser.add_argument('--sigma', default=None, type=float, help='desired sigma')
    parser.add_argument('--batch_size', default=128, type=int, help='the size of a batch')

    parser.add_argument('--device', type=str, default='cuda', choices=['cpu', 'cuda'])

    parser.add_argument('--R', default=0.8, type=float)
    parser.add_argument('--qR', default=0.9, type=float)
    parser.add_argument('--a', default=0.7, type=float, help='decay parameter of clipping threshold')
    parser.add_argument('--numOfstep',default=3, type=int)
    args = parser.parse_args()



    args.eps = 3
    args.clip = 50
    args.Method = "SDD-DPSGD"

    args.a = 0.5
    DPHAM10000(args)