import os
import sys
import torch
import torch.nn as nn
from click.core import F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from lsfb_dataset import LSFBIsolConfig, LSFBIsolLandmarks
from tqdm import tqdm
from pytorch_metric_learning import losses
import contrastive_training
import torch.optim as optim
import BackboneConfig
import fine_tuning_trainer
import Scheduler
from lightly.loss import NTXentLoss
import matplotlib.pyplot as plt
import sl_fpn_model
from sl_fpn_model import SL_FNP
from lsfb_transfo.loader import load_data
from lsfb_transfo.models import simclr, encoder
from lsfb_transfo.models.simsiam import SimSiam
from lsfb_transfo.models.byol import Byol
import pytorch_lightning as L
import torchmetrics as TM
import torch
from torch import nn, optim
#from lsfb_transfo.training.Reconstitution_2 import Reconstitution_2
from lsfb_transfo.training.reconstitution import Reconstitution
from pytorch_lightning.loggers import TensorBoardLogger

trainset = LSFBIsolLandmarks(LSFBIsolConfig(
    root="path/to/train",
    landmarks=('pose','left_hand', 'right_hand'),
    split = "train",
    n_labels= 500,
    sequence_max_length=30,
    show_progress=False,
))

testset = LSFBIsolLandmarks(LSFBIsolConfig(
    root="path/to/test",
    landmarks=('pose','left_hand', 'right_hand'),
    split = "test",
    n_labels= 500,
    sequence_max_length=30,
    show_progress=False,
))


train_loader =  load_data.CustomDataset.build_dataset(trainset)
test_loader = load_data.CustomDataset.build_dataset(testset)
config =  BackboneConfig.BackboneConfig()
backbone = encoder.ViTModel(**vars(config)).to('cuda')
bk_1 = SL_FNP(backbone).to('cuda')
bk = sl_fpn_model.sl_fnpModel(bk_1,100,train_loader).train()


class classifier(nn.Module):
   def __init__(self, backbone, num_classes):
        super().__init__()
        for param in backbone.parameters():
            param.requires_grad = False
        self.backbone = backbone
        self.fc = nn.Linear(500, 64)
        self.mlp = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 1024),
            nn.Linear(1024, 500),
        )
   def forward(self, x1,y,z1):
      x = self.backbone(x1,y,z1)
      x = self.mlp(x)
      x = self.fc(x)

      return x

cl = classifier(bk, 500).to('cuda')
class Module(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = cl
        self.criterion = nn.CrossEntropyLoss()
        num_classes = 500
        self.train_acc = TM.Accuracy(task='multiclass', num_classes=num_classes)
        self.train_top10_acc = TM.Accuracy(task='multiclass', num_classes=num_classes, top_k=10)
        self.train_top5_acc = TM.Accuracy(task='multiclass', num_classes=num_classes, top_k=5)
        self.train_top3_acc = TM.Accuracy(task='multiclass', num_classes=num_classes, top_k=3)
        self.val_acc = TM.Accuracy(task='multiclass', num_classes=num_classes)
        self.val_top5_acc = TM.Accuracy(task='multiclass', num_classes=num_classes, top_k=5)
        self.val_top3_acc = TM.Accuracy(task='multiclass', num_classes=num_classes, top_k=3)
        self.val_top10_acc = TM.Accuracy(task='multiclass', num_classes=num_classes, top_k=10)
        self.val_recall = TM.Recall(task='multiclass', num_classes=num_classes)

    def training_step(self, batch, batch_idx):
        left_hand, right_hand, pose, targets = batch
        left_hand = left_hand.to(torch.float32)
        right_hand = right_hand.to(torch.float32)
        pose = pose.to(torch.float32)
        logits = self.model(left_hand, right_hand, pose)
        loss = self.criterion(logits, targets)
        preds = torch.argmax(logits, dim=-1)
        self.train_acc(preds, targets)
        self.train_top5_acc(logits, targets)
        self.train_top3_acc(logits, targets)
        self.train_top10_acc(logits, targets)
        self.log('train_loss', loss, on_step=True, on_epoch=True)
        self.log('train_acc', self.train_acc, on_step=True, on_epoch=True)
        self.log('train_top10_acc', self.train_top5_acc, on_step=True, on_epoch=True)
        self.log('train_top3_acc', self.train_top3_acc, on_step=True, on_epoch=True)
        self.log('train_top5_acc', self.train_top10_acc, on_step=True, on_epoch=True)
        print(loss)
        return loss

    def validation_step(self, batch, batch_idx):
        left_hand, right_hand, pose, targets = batch
        left_hand = left_hand.to(torch.float32)
        right_hand = right_hand.to(torch.float32)
        pose = pose.to(torch.float32)
        logits = self.model(left_hand, right_hand, pose)
        loss = self.criterion(logits, targets)
        preds = torch.argmax(logits, dim=-1)
        self.val_acc(preds, targets)
        self.val_top5_acc(logits, targets)
        self.val_top3_acc(logits, targets)
        self.val_top10_acc(logits, targets)
        self.val_recall(preds, targets)
        self.log('val_loss', loss, on_step=True, on_epoch=True)
        self.log('val_acc', self.val_acc, on_step=True, on_epoch=True)
        self.log('val_top5_acc', self.val_top5_acc, on_step=True, on_epoch=True)
        self.log('val_top3_acc', self.val_top3_acc, on_step=True, on_epoch=True)
        self.log('val_top10_acc', self.val_top10_acc, on_step=True, on_epoch=True)
        self.log('val_recall', self.val_recall, on_step=True, on_epoch=True)

    def configure_optimizers(self):

        optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        scheduler = Scheduler.WarmupLinearScheduler(optimizer)
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
            }
        }
my_module = Module()
trainer = L.Trainer(max_epochs=1000)
trainer.fit(
   my_module,
   train_loader,
   test_loader
)


def generate_embeddings(model, dataloader):
    embeddings = []
    labels = []
    with torch.no_grad():
        for x in dataloader:
            l,r,p,target = x
            l = l.to('cuda')
            r = r.to('cuda')
            p = p.to('cuda')
            target = target.to('cuda')
            l = l.to(torch.float32)
            r = r.to(torch.float32)
            p = p.to(torch.float32)
            img = model(l,r,p)
            emb = img.flatten(start_dim=1)
            embeddings.append(emb.cpu())
            labels.append(target.cpu())
    embeddings = torch.cat(embeddings, 0)
    labels = torch.cat(labels, 0)
    embeddings = normalize(embeddings) 
    return embeddings, labels

from torch.utils.tensorboard import SummaryWriter
from sklearn.manifold import TSNE

def visualize_embeddings(embeddings, labels, log_dir="./log/to/embeddings"):
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    embeddings_np = embeddings.numpy()
    labels_np = labels.numpy()  
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embeddings_2d = tsne.fit_transform(embeddings_np)
    writer.add_embedding(
        embeddings_2d,
        metadata=labels_np, 
        tag='embeddings_2d'
    )
    writer.close()
    return embeddings_2d

def normalize(x):
    return (x - x.mean()) / x.std()

bk.eval().to('cuda')
embeddings, labels = generate_embeddings(bk, train_loader)
embeddings_2d = visualize_embeddings(embeddings, labels)