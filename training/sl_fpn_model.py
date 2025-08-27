import sys
import torch.optim as optim
import matplotlib.pyplot as plt
import torch.nn as nn
from tqdm import tqdm
import torch
from pytorch_metric_learning.losses import SupConLoss
import random
from lsfb_transfo.transforms.Contrastive_data_augmentation import *

class SL_FNP(nn.Module):
    def __init__(self, backbone):
        super(SL_FNP, self).__init__()
        # The backbone model (e.g., a Vision Transformer)
        self.backbone = backbone
        # The projection head
        self.mlp      = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
        )

    def forward(self, x,y,z):
        x = self.backbone(x,y,z)
        x = self.mlp(x)
        return x

class sl_fnpModel():
    
    def __init__(self, model, epoch, loader):
        self.model = model
        self.epoch = epoch
        self.train_loader = loader
        #  The multilayer perceptron (MLP) projector
        self.projector = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
        ).to('cuda')
        
        self.criterion = nn.MSELoss()
        self.optimizer = optim.SGD(list(self.model.parameters()+self.projector.parameters(), lr=0.001, momentum=0.9))

    # The augmentation function that permutes the first and last frames of the sequence
    def permute_first_last_frames(self, x,y, z):
        batch_size, seq_len, num_points, dim = x.shape
        num_frames = seq_len // 3
        num_frames2 = seq_len // 4
        permuted_indices_first = torch.stack([torch.randperm(num_frames) for _ in range(batch_size)])
        permuted_indices_last = torch.stack([torch.randperm(num_frames2) for _ in range(batch_size)])
        x_permuted = x.clone()  
        y_permuted = y.clone()
        z_permuted = z.clone()
        for i in range(batch_size):
           x_permuted[i, :num_frames] = x[i, permuted_indices_first[i]]
           y_permuted[i, :num_frames] = y[i, permuted_indices_first[i]]
           z_permuted[i, :num_frames] = z[i, permuted_indices_first[i]]
           x_permuted[i, -num_frames2:] = x[i, seq_len - num_frames2 + permuted_indices_last[i]]
           y_permuted[i, -num_frames2:] = y[i, seq_len - num_frames2 + permuted_indices_last[i]]
           z_permuted[i, -num_frames2:] = z[i, seq_len - num_frames2 + permuted_indices_last[i]]
        return x_permuted.to(torch.float32), y_permuted.to(torch.float32), z_permuted.to(torch.float32)

    def generate_inputs(self, x, y, z):
        x1 = self.permute_first_last_frames(x, y, z)
        return x1


    def plot_loss(self,epoch_losses):
        plt.figure(figsize=(8, 6))
        plt.plot(range(1, len(epoch_losses) + 1), epoch_losses, marker='o', label='Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss per Epoch')
        plt.grid(True)
        plt.legend()
        plt.savefig('Training_loss')
        plt.show()


    def train(self):
        epoch_losses = []
        std = []
        for epoch in range(self.epoch):
            running_loss = 0.0
            std_item = 0.0
            for id, feature in enumerate(tqdm(self.train_loader)):
                self.optimizer.zero_grad()
                left_hand, right_hand, pose = feature[0].to('cuda'), feature[1].to('cuda'), feature[2].to('cuda')
                new_left_hand, new_right_hand, new_pose  = self.generate_inputs(left_hand, right_hand, pose)
                nl, nr, np = self.generate_inputs(left_hand, right_hand, pose)
                z = self.model(left_hand.to(torch.float32), right_hand.to(torch.float32),pose.to(torch.float32))
                z1 = self.model(nl.to(torch.float32), nr.to(torch.float32), np.to(torch.float32))
                z2 = self.model(new_left_hand, new_right_hand,new_pose)
                loss1 = self.criterion(z1, z2)
                loss2 = self.criterion(z2, z)
                out_predictor = self.projector(z)
                loss3 = self.criterion(out_predictor, z2.detach())
                loss =  loss1 + loss2 + loss3
                loss.backward()
                self.optimizer.step()
                running_loss += loss.item()
                epoch_loss = running_loss / len(self.train_loader)
                std_epoch = std_item / len(self.train_loader)
                std_item = std_item + torch.std(z1.detach().cpu())
            std.append(std_epoch)
            epoch_losses.append(epoch_loss)
            print("la loss", epoch_loss)
            print("lecart type est", std_epoch)
        self.plot_loss(epoch_losses)
        self.plot_loss(std)
        return self.model.backbone