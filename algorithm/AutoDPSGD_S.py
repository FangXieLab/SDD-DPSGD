
import time
import torch
from torch.utils.data import TensorDataset
from tqdm import tqdm
import torch.nn.functional as F
import torch.nn as nn
from rdp_accountant import get_sigma
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score,matthews_corrcoef

class AutoDPSGD_S(object):
    def __init__(self, args):
        self.args = args
        self.mask = {}
        self.trainable_params = []

    def train(self, model, train_loader ,test_loader ,optimizer ,criterion ,R, qR, args):
        return_list = []
        model.to('cuda')

        optimizer.zero_grad()

        model.train()
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        optimizer.zero_grad()

        if (qR != 1):
            steplist = []
            stepn = args.n_epoch * (1 - qR) / (1 - qR ** args.numOfstep)
            steplist.append(stepn)
            for i in range(1, args.numOfstep):
                steplist.append(steplist[i - 1] * qR)
        else:
            steplist = []
            for i in range(args.numOfstep):
                steplist.append(args.n_epoch / args.numOfstep)

        optimizer.noise_multiplier = optimizer.noise_multiplier*(args.R**(args.numOfstep-1))
        for epoch in range(args.n_epoch):
            """---------------------adjust noise level by epoch------------------------"""
            for i in range(len(steplist)):
                if (epoch == int(sum(steplist[i:]))):
                    optimizer.noise_multiplier = optimizer.noise_multiplier/R
            print(f"steplist: {steplist}")
            print(f"sigma is {optimizer.noise_multiplier}")

            print(f"clippng threshold is {optimizer.l2_norm_clip}")
            time.sleep(1)

            if(args.dataset == 'HAM10000'):
                self.train_with_dp(model, train_loader, optimizer, criterion, 'cuda')
                metrics_dict = self.validate(model, test_loader, criterion, 'cuda', 7)
            elif(args.dataset == 'ISIC2019'):
                self.train_with_dp(model, train_loader, optimizer, criterion, 'cuda')
                metrics_dict = self.validate(model, test_loader, criterion, 'cuda', 8)
            print(f"Epoch [{epoch + 1}/{args.n_epoch}], Val Loss: {metrics_dict["val_loss"]:.4f}, Val Acc: {metrics_dict["val_acc"]:.4f}")
            print(metrics_dict)
            return_list.append(metrics_dict)
            time.sleep(1)
        return return_list

    def validate(self, model, val_loader, criterion, device, num_classes):
        """
        Validates the model on the given validation dataset and computes various metrics.

        Args:
            model: The model to be evaluated.
            val_loader: DataLoader for the validation set.
            criterion: The loss function.
            device: The device to run the model on (e.g., 'cuda' or 'cpu').
            num_classes: The total number of classes.

        Returns:
            A dictionary containing validation loss, overall metrics (accuracy, precision,
            recall, F1-score, MCC), and per-class metrics (including MCC).
        """
        model.eval()
        model.to(device)

        val_loss = 0.0

        all_predictions = []
        all_labels = []

        with torch.no_grad():
            with tqdm(val_loader, desc="Validation", unit="batch") as v:
                for images, labels in v:
                    images, labels = images.to(device), labels.to(device)

                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()

                    _, predicted = torch.max(outputs.data, 1)

                    all_predictions.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

                    v.set_postfix(loss=loss.item())


        y_true = np.array(all_labels)
        y_pred = np.array(all_predictions)


        avg_loss = val_loss / len(val_loader)
        accuracy = np.mean(y_true == y_pred)

        macro_precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
        macro_recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
        macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        mcc = matthews_corrcoef(y_true, y_pred)

        per_class_precision = precision_score(y_true, y_pred, average=None, zero_division=0)
        per_class_recall = recall_score(y_true, y_pred, average=None, zero_division=0)
        per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

        class_correct = [0] * num_classes
        class_total = [0] * num_classes
        for label, pred in zip(y_true, y_pred):
            if label == pred:
                class_correct[label] += 1
            class_total[label] += 1
        per_class_accuracy = [100 * c / t if t > 0 else 0 for c, t in zip(class_correct, class_total)]

        per_class_mcc = []
        for i in range(num_classes):

            binary_true = (y_true == i)
            binary_pred = (y_pred == i)

            class_mcc = matthews_corrcoef(binary_true, binary_pred)
            per_class_mcc.append(class_mcc)

        metrics_dict = {
            'val_loss': avg_loss,
            'val_acc': accuracy,
            'overall': {
                'accuracy': accuracy,
                'precision': macro_precision,
                'recall': macro_recall,
                'f1_score': macro_f1,
                'mcc': mcc
            },
            'per_class': {

                'accuracy': per_class_accuracy,
                'precision': per_class_precision.tolist(),
                'recall': per_class_recall.tolist(),
                'f1_score': per_class_f1.tolist(),
                'mcc': per_class_mcc
            }
        }

        return metrics_dict




    def train_with_dp(self, model, train_loader, optimizer, criterion,device):

        train_loss = 0.0
        train_acc = 0.


        with tqdm(train_loader, desc="Training", unit="batch") as t:

            for id, (data, target) in enumerate(t):
                data, target = data.to(device), target.to(device)
                optimizer.zero_accum_grad()
                for iid, (X_microbatch, y_microbatch) in enumerate(TensorDataset(data, target)):

                    optimizer.zero_microbatch_grad()
                    output = model(torch.unsqueeze(X_microbatch, 0))

                    if len(output.shape) == 2:
                        output = torch.squeeze(output, 0)

                    loss = criterion(output, y_microbatch)
                    loss.backward()

                    optimizer.microbatch_step()
                optimizer.step_dp()
                t.set_postfix(loss=loss.item())


        return train_loss, train_acc

    def train_with_dp_pad(self, model, train_loader, optimizer, criterion,device):

        train_loss = 0.0
        train_acc = 0.


        with tqdm(train_loader, desc="Training", unit="batch") as t:

            for id, (data,meta_data, target) in enumerate(t):
                data, meta_data,target = data.to(device), meta_data.to(device),target.to(device)
                optimizer.zero_accum_grad()
                for iid, (X_microbatch,meta_data_m ,y_microbatch) in enumerate(TensorDataset(data,meta_data, target)):

                    optimizer.zero_microbatch_grad()
                    output = model(torch.unsqueeze(X_microbatch, 0),torch.unsqueeze(meta_data_m, 0))

                    if len(output.shape) == 2:
                        output = torch.squeeze(output, 0)

                    loss = criterion(output, y_microbatch)
                    loss.backward()
                    optimizer.microbatch_step()
                optimizer.step_dp()


        return train_loss, train_acc