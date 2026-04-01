import argparse
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
from PIL import Image
import os

from rdp_accountant import get_privacy_spent, compute_rdp, get_sigma, get_sigma_list, get_sigma_Auto,get_sigma_Autos
from dp_optimizer import get_dp_optimizer

from algorithm.SDD_DPSGD import SDD_DPSGD
from algorithm.DPSGD import DPSGD
from algorithm.AutoDPSGD_L import AutoDPSGD_L
from algorithm.AutoDPSGD_S import AutoDPSGD_S



class ISIC2019_Dataset(Dataset):
    """PyTorch Dataset for ISIC 2019"""

    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        image_path = self.df.iloc[idx]['image_path']
        label = self.df.iloc[idx]['label_encoded']

        image = Image.open(image_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


def getISIC2019_dataset(batch_size, data_dir, ground_truth_path, metadata_path):

    print("==> Preparing ISIC 2019 dataset...")


    df_truth = pd.read_csv(ground_truth_path)
    df_meta = pd.read_csv(metadata_path)


    class_columns = df_truth.columns.tolist()[1:]
    df_truth['label'] = df_truth[class_columns].idxmax(axis=1)

    df_merged = pd.merge(df_truth[['image', 'label']], df_meta[['image', 'age_approx', 'anatom_site_general', 'sex']],
                         on='image')


    df_merged['image_path'] = df_merged['image'].apply(lambda x: os.path.join(data_dir, x + '.jpg'))


    le = LabelEncoder()
    df_merged['label_encoded'] = le.fit_transform(df_merged['label'])


    print("ISIC 2019 Class Distribution:")
    print(df_merged['label'].value_counts())


    train_df, val_df = train_test_split(df_merged, test_size=0.2, random_state=42, stratify=df_merged['label_encoded'])


    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }


    training_set = ISIC2019_Dataset(train_df, transform=data_transforms['train'])
    test_set = ISIC2019_Dataset(val_df, transform=data_transforms['val'])

    train_loader = DataLoader(training_set, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, val_loader, training_set, test_set, df_merged




def DP_ISIC2019(args):
    print('===================================================================================================')
    print('==> Preparing data..')


    train_loader, val_loader, training_set, test_set, df_merged = getISIC2019_dataset(
        batch_size=args.batch_size,
        data_dir=args.data_dir,  # e.g., './ISIC_2019_Training_Input'
        ground_truth_path=args.ground_truth_path,  # e.g., './ISIC_2019_Training_GroundTruth.csv'
        metadata_path=args.metadata_path  # e.g., './ISIC_2019_Training_Metadata.csv'
    )

    n_training = len(training_set)
    n_test = len(test_set)
    print('# of training examples: ', n_training, '# of testing examples: ', n_test)

    noise_multiplier_list = []
    sampling_prob = (args.batch_size / n_training)
    steps = int(args.n_epoch / sampling_prob)
    if (args.sigma is None and args.eps is not None):
        if (args.Method in ['SDD-DPSGD']):
            sigma, eps = get_sigma_list(float(sampling_prob), steps, args.eps, args.delta, args.R, args.qR,
                                        args.numOfstep)
        elif (args.Method in ['Auto-DPSGD-S']):
            args.qR = 1
            sigma, eps = get_sigma_list(float(sampling_prob), steps, args.eps, args.delta, args.R, args.qR,
                                        args.numOfstep)
        elif (args.Method == 'Auto-DPSGD-L'):
            sigma, eps = get_sigma_Auto(float(sampling_prob), steps, args.eps, args.delta)
        else:
            sigma, eps = get_sigma(float(sampling_prob), steps, args.eps, args.delta)
        noise_multiplier = sigma
    elif (args.sigma is not None and args.eps is None):
        max_order = 64
        orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, max_order + 1))
        rdp = steps * compute_rdp(sampling_prob, args.sigma, 1, orders)
        eps, _, opt_order = get_privacy_spent(orders, rdp, target_delta=args.delta)
        noise_multiplier = args.sigma
    else:
        print("give eps, or sigma only")
        return

    if (args.private):
        print('noise scale: ', noise_multiplier, 'privacy guarantee: ', eps)

    print('\n==> Start training')

    net = models.resnet50(pretrained=True)

    net.fc = nn.Linear(in_features=2048, out_features=8)
    net.to("cuda")



    if (args.private):
        criterion = nn.CrossEntropyLoss(reduction='sum')
    else:
        criterion = nn.CrossEntropyLoss()

    if (args.Method == 'DPSGD'):
        trainer = DPSGD(args)
        optimizer = get_dp_optimizer('SGD', args.lr, args.clip, noise_multiplier, noise_multiplier_list,
                                     args.batch_size,
                                     1, net)
        trainer.train(net, train_loader, val_loader, optimizer, criterion, args)
    elif (args.Method == 'SDD-DPSGD'):
        optimizer = get_dp_optimizer('SGD', args.lr, args.clip, noise_multiplier, noise_multiplier_list,
                                     args.batch_size, 1, net)
        trainer = SDD_DPSGD(args)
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

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='ISIC 2019 DP Training')

    parser.add_argument('--data_dir', type=str, default=r'data\ISIC_2019\ISIC_2019_Training_Input\ISIC_2019_Training_Input', help='Path to ISIC 2019 image folder')
    parser.add_argument('--ground_truth_path', type=str, default=r"data\ISIC_2019\ISIC_2019_Training_GroundTruth.csv", help='Path to ISIC 2019 GroundTruth CSV')
    parser.add_argument('--metadata_path', type=str, default=r"\data\ISIC_2019\ISIC_2019_Training_Metadata.csv", help='Path to ISIC 2019 Metadata CSV')

    ## general arguments
    parser.add_argument('--dataset', default='ISIC2019', type=str)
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
    parser.add_argument('--numOfstep', default=3, type=int)
    args = parser.parse_args()


    args.clip = 50
    args.eps = 16
    args.n_epoch = 50
    args.batch_size = 256
    args.lr = 0.001
    # args.Method = 'Auto-DP-SGD-SA'

    # args.Method = 'DP-SGD'
    args.Method = 'Auto-DPSGD-L'
    # args.Method = 'SAD-DP-SGD'
    #args.Method = 'DP-SGD-GA'
    DP_ISIC2019(args)

    # args.eps = 3
    # DPH_ISIC2019(args)
