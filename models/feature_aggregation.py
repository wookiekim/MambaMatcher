import torch
from torch import nn
from torch.nn import functional as F
from xformers.ops import memory_efficient_attention
import math
from einops import rearrange, repeat, reduce

from mamba_ssm import Mamba
from models.mamba_aggregator import Mamba1D_bidirectional, PlainMamba2D
from utils.zorder_curve import *

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SelfCrossAttention(nn.Module):
    def __init__(self, channels, heads=8, dropout_rate=0.1):
        super(SelfCrossAttention, self).__init__()
        self.channels = channels
        self.heads = heads
        self.scale = (self.channels // self.heads) ** -0.5
        self.dropout = nn.Dropout(dropout_rate)

        # Feed-forward network
        self.linear1 = nn.Linear(channels, channels * 4)
        self.linear2 = nn.Linear(channels * 4, channels)

        # Layer normalization
        # self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels // heads)
        self.norm3 = nn.LayerNorm(channels // heads)
        self.norm4 = nn.LayerNorm(channels)

        # Projection layers for self-attention
        self.query_proj = nn.Linear(channels, channels)
        self.key_proj = nn.Linear(channels, channels)
        self.value_proj = nn.Linear(channels, channels)

    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        seq_len = h * w

        # Generate dynamic sinusoidal positional embeddings
        pos_emb = self.create_sinusoidal_embeddings(seq_len, c).to(x1.device).unsqueeze(0)  # Shape: (1, seq_len, c)

        # Step 1: Flatten BxCxHxW to Bx(HxW)xC and add positional embeddings
        x1_flat = x1.permute(0, 2, 3, 1).reshape(b, seq_len, c) + pos_emb
        x2_flat = x2.permute(0, 2, 3, 1).reshape(b, seq_len, c) + pos_emb

        # Projection for self-attention
        q1 = rearrange(self.query_proj(x1_flat), 'b n (h c) -> (b h) n c', h=self.heads)
        k1 = rearrange(self.key_proj(x1_flat), 'b n (h c) -> (b h) n c', h=self.heads)
        v1 = rearrange(self.value_proj(x1_flat), 'b n (h c) -> (b h) n c', h=self.heads)

        q2 = rearrange(self.query_proj(x2_flat), 'b n (h c) -> (b h) n c', h=self.heads)
        k2 = rearrange(self.key_proj(x2_flat), 'b n (h c) -> (b h) n c', h=self.heads)
        v2 = rearrange(self.value_proj(x2_flat), 'b n (h c) -> (b h) n c', h=self.heads)

        x1_flat = rearrange(x1_flat, 'b n (h c) -> (b h) n c', h=self.heads)
        x2_flat = rearrange(x2_flat, 'b n (h c) -> (b h) n c', h=self.heads)

        # Self-attention
        x1_att = self.norm2(self.dropout(memory_efficient_attention(q1, k1, v1, attn_bias=None, scale=self.scale)) + x1_flat)
        x2_att = self.norm2(self.dropout(memory_efficient_attention(q2, k2, v2, attn_bias=None, scale=self.scale)) + x2_flat)

        # Cross-attention
        x1_out = self.norm3(self.dropout(memory_efficient_attention(x1_att, x2_att, x2_att, attn_bias=None, scale=self.scale)) + x1_att)
        x2_out = self.norm3(self.dropout(memory_efficient_attention(x2_att, x1_att, x1_att, attn_bias=None, scale=self.scale)) + x2_att)

        x1_out = rearrange(x1_out, '(b h) n c -> b n (h c)', b=b, h=self.heads)
        x2_out = rearrange(x2_out, '(b h) n c -> b n (h c)', b=b, h=self.heads)

        # Feed-forward network
        x1_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x1_out)))) + x1_out)
        x2_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x2_out)))) + x2_out)

        # Reshape back to BxCxHxW
        x1_final = rearrange(x1_final, 'b (h w) c -> b c h w', h=h, w=w)
        x2_final = rearrange(x2_final, 'b (h w) c -> b c h w', h=h, w=w)

        return x1_final, x2_final

    def create_sinusoidal_embeddings(self, seq_len, channels):
        position = torch.arange(seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, channels, 2) * -(math.log(10000.0) / channels))
        pe = torch.zeros(seq_len, channels)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe
    

class SelfAttention(nn.Module):
    def __init__(self, channels, heads=8, dropout_rate=0.1):
        super(SelfAttention, self).__init__()
        self.channels = channels
        self.heads = heads
        self.scale = (self.channels // self.heads) ** -0.5
        self.dropout = nn.Dropout(dropout_rate)

        # Feed-forward network
        self.linear1 = nn.Linear(channels, channels * 4)
        self.linear2 = nn.Linear(channels * 4, channels)

        # Layer normalization
        # self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels // self.heads)
        self.norm4 = nn.LayerNorm(channels)

        # Projection layers for self-attention
        self.query_proj = nn.Linear(channels, channels)
        self.key_proj = nn.Linear(channels, channels)
        self.value_proj = nn.Linear(channels, channels)

    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        seq_len = h * w

        # Generate dynamic sinusoidal positional embeddings
        pos_emb = self.create_sinusoidal_embeddings(seq_len, c).to(x1.device).unsqueeze(0)  # Shape: (1, seq_len, c)

        # Step 1: Flatten BxCxHxW to Bx(HxW)xC and add positional embeddings
        x1_flat = x1.permute(0, 2, 3, 1).reshape(b, seq_len, c) + pos_emb
        x2_flat = x2.permute(0, 2, 3, 1).reshape(b, seq_len, c) + pos_emb

        # Projection for self-attention
        q1 = rearrange(self.query_proj(x1_flat), 'b n (h c) -> (b h) n c', h=self.heads)
        k1 = rearrange(self.key_proj(x1_flat), 'b n (h c) -> (b h) n c', h=self.heads)
        v1 = rearrange(self.value_proj(x1_flat), 'b n (h c) -> (b h) n c', h=self.heads)

        q2 = rearrange(self.query_proj(x2_flat), 'b n (h c) -> (b h) n c', h=self.heads)
        k2 = rearrange(self.key_proj(x2_flat), 'b n (h c) -> (b h) n c', h=self.heads)
        v2 = rearrange(self.value_proj(x2_flat), 'b n (h c) -> (b h) n c', h=self.heads)

        x1_flat = rearrange(x1_flat, 'b n (h c) -> (b h) n c', h=self.heads)
        x2_flat = rearrange(x2_flat, 'b n (h c) -> (b h) n c', h=self.heads)

        # Self-attention
        x1_att = self.norm2(self.dropout(memory_efficient_attention(q1, k1, v1, attn_bias=None, scale=self.scale)) + x1_flat)
        x2_att = self.norm2(self.dropout(memory_efficient_attention(q2, k2, v2, attn_bias=None, scale=self.scale)) + x2_flat)

        x1_att = rearrange(x1_att, '(b h) n c -> b n (h c)', b=b, h=self.heads)
        x2_att = rearrange(x2_att, '(b h) n c -> b n (h c)', b=b, h=self.heads)

        # Feed-forward network
        x1_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x1_att)))) + x1_att)
        x2_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x2_att)))) + x2_att)

        # Reshape back to BxCxHxW
        x1_final = rearrange(x1_final, 'b (h w) c -> b c h w', h=h, w=w)
        x2_final = rearrange(x2_final, 'b (h w) c -> b c h w', h=h, w=w)

        return x1_final, x2_final
    
    def create_sinusoidal_embeddings(self, seq_len, channels):
        position = torch.arange(seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, channels, 2) * -(math.log(10000.0) / channels))
        pe = torch.zeros(seq_len, channels)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

class ConcatSelfAttention(nn.Module):
    def __init__(self, channels, heads=8, dropout_rate=0.1):
        super(ConcatSelfAttention, self).__init__()
        self.channels = channels
        self.heads = heads
        self.scale = (self.channels // self.heads) ** -0.5
        self.dropout = nn.Dropout(dropout_rate)

        # Feed-forward network
        self.linear1 = nn.Linear(channels, channels * 4)
        self.linear2 = nn.Linear(channels * 4, channels)

        # Layer normalization
        self.norm2 = nn.LayerNorm(channels // heads)
        self.norm4 = nn.LayerNorm(channels)

        # Projection layers for self-attention
        self.query_proj = nn.Linear(channels, channels)
        self.key_proj = nn.Linear(channels, channels)
        self.value_proj = nn.Linear(channels, channels)

    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        seq_len = h * w * 2

        # Generate dynamic sinusoidal positional embeddings
        pos_emb = self.create_sinusoidal_embeddings(seq_len, c).to(x1.device).unsqueeze(0)  # Shape: (1, seq_len, c)

        # Step 1: Flatten BxCxHxW to Bx(HxW)xC and concat them together 
        # Then add positional embeddings
        x1_flat = x1.permute(0, 2, 3, 1).reshape(b, seq_len // 2, c) 
        x2_flat = x2.permute(0, 2, 3, 1).reshape(b, seq_len // 2, c) 

        x_flat = torch.cat((x1_flat, x2_flat), dim=1) + pos_emb

        q = rearrange(self.query_proj(x_flat), 'b n (h c) -> (b h) n c', h=self.heads)
        k = rearrange(self.key_proj(x_flat), 'b n (h c) -> (b h) n c', h=self.heads)
        v = rearrange(self.value_proj(x_flat), 'b n (h c) -> (b h) n c', h=self.heads)

        x_flat = rearrange(x_flat, 'b n (h c) -> (b h) n c', h=self.heads)

        # Self-attention
        x_att = self.norm2(self.dropout(memory_efficient_attention(q, k, v, attn_bias=None, scale=self.scale)) + x_flat)

        x_att = rearrange(x_att, '(b h) n c -> b n (h c)', b=b, h=self.heads)

        # Feed-forward network
        x_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x_att)))) + x_att)

        # Reshape back to BxCxHxW
        x_final = x_final.reshape(b, 2, c, h, w).permute(0, 2, 3, 4, 1)
        x1_final, x2_final = torch.chunk(x_final, 2, dim=-1)

        return x1_final.squeeze(-1), x2_final.squeeze(-1)
    
    def create_sinusoidal_embeddings(self, seq_len, channels):
        position = torch.arange(seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, channels, 2) * -(math.log(10000.0) / channels))
        pe = torch.zeros(seq_len, channels)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe


class Conv1x1d(nn.Module):
    def __init__(self, channels, dropout_rate=0.1):
        super(Conv1x1d, self).__init__()
        self.channels = channels
        self.dropout = nn.Dropout(dropout_rate)

        # Convolutional network
        self.conv1 = nn.Conv2d(in_channels=channels, out_channels=channels * 4, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels=channels * 4, out_channels=channels, kernel_size=1, stride=1, padding=0)


    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        
        x1_final = self.dropout(self.conv2(F.relu(self.conv1(x1))))
        x2_final = self.dropout(self.conv2(F.relu(self.conv1(x2))))

        return x1_final, x2_final

class Conv1x1d_CrossAttn(nn.Module):
    def __init__(self, channels, heads=8, dropout_rate=0.1):
        super(Conv1x1d_CrossAttn, self).__init__()
        self.channels = channels
        self.heads = heads
        self.scale = (self.channels // self.heads) ** -0.5
        self.dropout = nn.Dropout(dropout_rate)

         # Feed-forward network
        self.linear1 = nn.Linear(channels, channels * 4)
        self.linear2 = nn.Linear(channels * 4, channels)

        # Convolutional network
        self.conv1 = nn.Conv2d(in_channels=channels, out_channels=channels * 4, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels=channels * 4, out_channels=channels, kernel_size=1, stride=1, padding=0)

        # Projection layers for self-attention
        self.query_proj = nn.Linear(channels // self.heads, channels // self.heads)
        self.key_proj = nn.Linear(channels // self.heads, channels // self.heads)
        self.value_proj = nn.Linear(channels // self.heads, channels // self.heads)

        self.norm3 = nn.LayerNorm(channels // self.heads)
        self.norm4 = nn.LayerNorm(channels)


    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        seq_len = h * w
        
        x1 = self.dropout(self.conv2(F.relu(self.conv1(x1))))
        x2 = self.dropout(self.conv2(F.relu(self.conv1(x2))))

         # Step 1: Flatten BxCxHxW to Bx(HxW)xC and add positional embeddings
        x1_flat = x1.permute(0, 2, 3, 1).reshape(b, seq_len, c) 
        x2_flat = x2.permute(0, 2, 3, 1).reshape(b, seq_len, c)

        x1_flat = rearrange(x1_flat, 'b n (h c) -> (b h) n c', h=self.heads)
        x2_flat = rearrange(x2_flat, 'b n (h c) -> (b h) n c', h=self.heads)

        # Projection for self-attention
        q1 = self.query_proj(x1_flat)
        k1 = self.key_proj(x1_flat)
        v1 = self.value_proj(x1_flat)

        q2 = self.query_proj(x2_flat)
        k2 = self.key_proj(x2_flat)
        v2 = self.value_proj(x2_flat)

         # Cross-attention
        x1_out = self.norm3(self.dropout(memory_efficient_attention(q1, k2, v2, attn_bias=None, scale=self.scale)) + x1_flat)
        x2_out = self.norm3(self.dropout(memory_efficient_attention(q2, k1, v1, attn_bias=None, scale=self.scale)) + x2_flat)

        x1_out = rearrange(x1_out, '(b h) n c -> b n (h c)', h=self.heads)
        x2_out = rearrange(x2_out, '(b h) n c -> b n (h c)', h=self.heads)

        # Feed-forward network
        x1_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x1_out)))) + x1_out)
        x2_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x2_out)))) + x2_out)

        # Reshape back to BxCxHxW
        x1_final = x1_final.reshape(b, h, w, c).permute(0, 3, 1, 2)
        x2_final = x2_final.reshape(b, h, w, c).permute(0, 3, 1, 2)

        return x1_final, x2_final


class Conv2D_k3(nn.Module):
    def __init__(self, channels, dropout_rate=0.1):
        super(Conv2D_k3, self).__init__()
        self.channels = channels
        self.dropout = nn.Dropout(dropout_rate)

        # Convolutional network
        self.conv1 = nn.Conv2d(in_channels=channels, out_channels=channels * 4, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=channels * 4, out_channels=channels, kernel_size=3, stride=1, padding=1)


    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        
        x1_final = self.dropout(self.conv2(F.relu(self.conv1(x1))))
        x2_final = self.dropout(self.conv2(F.relu(self.conv1(x2))))

        return x1_final, x2_final

class Conv2D_k3_CrossAttn(nn.Module):
    def __init__(self, channels, heads=8, dropout_rate=0.1):
        super(Conv2D_k3_CrossAttn, self).__init__()
        self.channels = channels
        self.heads = heads
        self.scale = (self.channels // self.heads) ** -0.5
        self.dropout = nn.Dropout(dropout_rate)

         # Feed-forward network
        self.linear1 = nn.Linear(channels, channels * 4)
        self.linear2 = nn.Linear(channels * 4, channels)

        # Convolutional network
        self.conv1 = nn.Conv2d(in_channels=channels, out_channels=channels * 4, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=channels * 4, out_channels=channels, kernel_size=3, stride=1, padding=1)

        # Projection layers for self-attention
        self.query_proj = nn.Linear(channels // self.heads, channels // self.heads)
        self.key_proj = nn.Linear(channels // self.heads, channels // self.heads)
        self.value_proj = nn.Linear(channels // self.heads, channels // self.heads)

        self.norm3 = nn.LayerNorm(channels // self.heads)
        self.norm4 = nn.LayerNorm(channels)


    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        seq_len = h * w
        
        x1 = self.dropout(self.conv2(F.relu(self.conv1(x1))))
        x2 = self.dropout(self.conv2(F.relu(self.conv1(x2))))

         # Step 1: Flatten BxCxHxW to Bx(HxW)xC and add positional embeddings
        x1_flat = x1.permute(0, 2, 3, 1).reshape(b, seq_len, c) 
        x2_flat = x2.permute(0, 2, 3, 1).reshape(b, seq_len, c)

        x1_flat = rearrange(x1_flat, 'b n (h c) -> (b h) n c', h=self.heads)
        x2_flat = rearrange(x2_flat, 'b n (h c) -> (b h) n c', h=self.heads)

        # Projection for self-attention
        q1 = self.query_proj(x1_flat)
        k1 = self.key_proj(x1_flat)
        v1 = self.value_proj(x1_flat)

        q2 = self.query_proj(x2_flat)
        k2 = self.key_proj(x2_flat)
        v2 = self.value_proj(x2_flat)

         # Cross-attention
        x1_out = self.norm3(self.dropout(memory_efficient_attention(q1, k2, v2, attn_bias=None, scale=self.scale)) + x1_flat)
        x2_out = self.norm3(self.dropout(memory_efficient_attention(q2, k1, v1, attn_bias=None, scale=self.scale)) + x2_flat)

        x1_out = rearrange(x1_out, '(b h) n c -> b n (h c)', h=self.heads)
        x2_out = rearrange(x2_out, '(b h) n c -> b n (h c)', h=self.heads)

        # Feed-forward network
        x1_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x1_out)))) + x1_out)
        x2_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x2_out)))) + x2_out)

        # Reshape back to BxCxHxW
        x1_final = x1_final.reshape(b, h, w, c).permute(0, 3, 1, 2)
        x2_final = x2_final.reshape(b, h, w, c).permute(0, 3, 1, 2)

        return x1_final, x2_final


class Conv2D_k5(nn.Module):
    def __init__(self, channels, dropout_rate=0.1):
        super(Conv2D_k5, self).__init__()
        self.channels = channels
        self.dropout = nn.Dropout(dropout_rate)

        # Convolutional network
        self.conv1 = nn.Conv2d(in_channels=channels, out_channels=channels * 4, kernel_size=5, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=channels * 4, out_channels=channels, kernel_size=5, stride=1, padding=1)


    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        
        x1_final = self.dropout(self.conv2(F.relu(self.conv1(x1))))
        x2_final = self.dropout(self.conv2(F.relu(self.conv1(x2))))

        return x1_final, x2_final

class Conv2D_k5_CrossAttn(nn.Module):
    def __init__(self, channels, heads=8, dropout_rate=0.1):
        super(Conv2D_k5_CrossAttn, self).__init__()
        self.channels = channels
        self.heads = heads
        self.scale = (self.channels // self.heads) ** -0.5
        self.dropout = nn.Dropout(dropout_rate)

         # Feed-forward network
        self.linear1 = nn.Linear(channels, channels * 4)
        self.linear2 = nn.Linear(channels * 4, channels)

        # Convolutional network
        self.conv1 = nn.Conv2d(in_channels=channels, out_channels=channels * 4, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv2d(in_channels=channels * 4, out_channels=channels, kernel_size=5, stride=1, padding=2)

        # Projection layers for self-attention
        self.query_proj = nn.Linear(channels // self.heads, channels // self.heads)
        self.key_proj = nn.Linear(channels // self.heads, channels // self.heads)
        self.value_proj = nn.Linear(channels // self.heads, channels // self.heads)

        self.norm3 = nn.LayerNorm(channels // self.heads)
        self.norm4 = nn.LayerNorm(channels)


    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        seq_len = h * w
        
        x1 = self.dropout(self.conv2(F.relu(self.conv1(x1))))
        x2 = self.dropout(self.conv2(F.relu(self.conv1(x2))))

         # Step 1: Flatten BxCxHxW to Bx(HxW)xC and add positional embeddings
        x1_flat = x1.permute(0, 2, 3, 1).reshape(b, seq_len, c) 
        x2_flat = x2.permute(0, 2, 3, 1).reshape(b, seq_len, c)

        x1_flat = rearrange(x1_flat, 'b n (h c) -> (b h) n c', h=self.heads)
        x2_flat = rearrange(x2_flat, 'b n (h c) -> (b h) n c', h=self.heads)

        # Projection for self-attention
        q1 = self.query_proj(x1_flat)
        k1 = self.key_proj(x1_flat)
        v1 = self.value_proj(x1_flat)

        q2 = self.query_proj(x2_flat)
        k2 = self.key_proj(x2_flat)
        v2 = self.value_proj(x2_flat)

         # Cross-attention
        x1_out = self.norm3(self.dropout(memory_efficient_attention(q1, k2, v2, attn_bias=None, scale=self.scale)) + x1_flat)
        x2_out = self.norm3(self.dropout(memory_efficient_attention(q2, k1, v1, attn_bias=None, scale=self.scale)) + x2_flat)

        x1_out = rearrange(x1_out, '(b h) n c -> b n (h c)', h=self.heads)
        x2_out = rearrange(x2_out, '(b h) n c -> b n (h c)', h=self.heads)

        # Feed-forward network
        x1_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x1_out)))) + x1_out)
        x2_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x2_out)))) + x2_out)

        # Reshape back to BxCxHxW
        x1_final = x1_final.reshape(b, h, w, c).permute(0, 3, 1, 2)
        x2_final = x2_final.reshape(b, h, w, c).permute(0, 3, 1, 2)

        return x1_final, x2_final


class MambaFeat(nn.Module):
    def __init__(self, channels,):
        super(MambaFeat, self).__init__()
        self.channels = channels

        # Mamba network
        self.mamba = Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=channels,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=2,  # Block expansion factor
            )

    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        
        x1 = rearrange(x1, 'b c h w -> b (h w) c')
        x2 = rearrange(x2, 'b c h w -> b (h w) c')

        x1 = self.mamba(x1)
        x2 = self.mamba(x2)

        x1_final = rearrange(x1, 'b (h w) c -> b c h w', h=h, w=w)
        x2_final = rearrange(x2, 'b (h w) c -> b c h w', h=h, w=w)   

        return x1_final, x2_final


class MambaFeatBidirectional(nn.Module):
    def __init__(self, channels,):
        super(MambaFeatBidirectional, self).__init__()
        self.channels = channels

        # Mamba network
        self.mamba = Mamba1D_bidirectional(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=channels,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=2,  # Block expansion factor
            )

    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        
        x1 = rearrange(x1, 'b c h w -> b (h w) c')
        x2 = rearrange(x2, 'b c h w -> b (h w) c')

        x1 = self.mamba(x1)
        x2 = self.mamba(x2)

        x1_final = rearrange(x1, 'b (h w) c -> b c h w', h=h, w=w)
        x2_final = rearrange(x2, 'b (h w) c -> b c h w', h=h, w=w)   

        return x1_final, x2_final


class MambaFeatZOrdering(nn.Module):
    def __init__(self, channels,):
        super(MambaFeatZOrdering, self).__init__()
        self.channels = channels

        flattened_indices = convert_to_flat_index_2d(30, 30, generate_morton_curve_indices_2d(30, 30))
        flattened_indices = torch.LongTensor(flattened_indices).unsqueeze(0)
        self.register_buffer('flattened_indices', flattened_indices)

        original_indices = torch.sort(flattened_indices, dim=1)[1]
        self.register_buffer('original_indices', original_indices)

        # Mamba network
        self.mamba = Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=channels,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=2,  # Block expansion factor
            )

    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        
        x1 = rearrange(x1, 'b c h w -> b (h w) c')
        x2 = rearrange(x2, 'b c h w -> b (h w) c')

        indices = self.flattened_indices.repeat(b, 1)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_x1 = torch.gather(x1, 1, indices.unsqueeze(2).expand(-1, -1, c))
        sorted_x2 = torch.gather(x2, 1, indices.unsqueeze(2).expand(-1, -1, c))

        x1 = self.mamba(sorted_x1)
        x2 = self.mamba(sorted_x2)

        original_indices= self.original_indices.repeat(b, 1)

        x1 = torch.gather(x1, 1, original_indices.unsqueeze(2).expand(-1, -1, c))
        x2 = torch.gather(x2, 1, original_indices.unsqueeze(2).expand(-1, -1, c))

        x1_final = rearrange(x1, 'b (h w) c -> b c h w', h=h, w=w)
        x2_final = rearrange(x2, 'b (h w) c -> b c h w', h=h, w=w)   

        return x1_final, x2_final


class MambaFeat_CrossAttn(nn.Module):
    def __init__(self, channels, heads=8, dropout_rate=0.1):
        super(MambaFeat_CrossAttn, self).__init__()
        self.channels = channels
        self.heads = heads
        self.scale = (self.channels // self.heads) ** -0.5
        self.dropout = nn.Dropout(dropout_rate)

         # Feed-forward network
        self.linear1 = nn.Linear(channels, channels * 4)
        self.linear2 = nn.Linear(channels * 4, channels)

        self.mamba = Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=channels,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=2,  # Block expansion factor
            )

        # Projection layers for self-attention
        self.query_proj = nn.Linear(channels // self.heads, channels // self.heads)
        self.key_proj = nn.Linear(channels // self.heads, channels // self.heads)
        self.value_proj = nn.Linear(channels // self.heads, channels // self.heads)

        self.norm3 = nn.LayerNorm(channels // self.heads)
        self.norm4 = nn.LayerNorm(channels)


    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        seq_len = h * w
        
        x1 = rearrange(x1, 'b c h w -> b (h w) c')
        x2 = rearrange(x2, 'b c h w -> b (h w) c')

        x1 = self.mamba(x1)
        x2 = self.mamba(x2)

        x1_flat = rearrange(x1, 'b n (h c) -> (b h) n c', h=self.heads)
        x2_flat = rearrange(x2, 'b n (h c) -> (b h) n c', h=self.heads)

        # Projection for self-attention
        q1 = self.query_proj(x1_flat)
        k1 = self.key_proj(x1_flat)
        v1 = self.value_proj(x1_flat)

        q2 = self.query_proj(x2_flat)
        k2 = self.key_proj(x2_flat)
        v2 = self.value_proj(x2_flat)

         # Cross-attention
        x1_out = self.norm3(self.dropout(memory_efficient_attention(q1, k2, v2, attn_bias=None, scale=self.scale)) + x1_flat)
        x2_out = self.norm3(self.dropout(memory_efficient_attention(q2, k1, v1, attn_bias=None, scale=self.scale)) + x2_flat)

        x1_out = rearrange(x1_out, '(b h) n c -> b n (h c)', h=self.heads)
        x2_out = rearrange(x2_out, '(b h) n c -> b n (h c)', h=self.heads)

        # Feed-forward network
        x1_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x1_out)))) + x1_out)
        x2_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x2_out)))) + x2_out)

        # Reshape back to BxCxHxW
        x1_final = x1_final.reshape(b, h, w, c).permute(0, 3, 1, 2)
        x2_final = x2_final.reshape(b, h, w, c).permute(0, 3, 1, 2)

        return x1_final, x2_final


class SimbaFeat(nn.Module):
    def __init__(self, channels,):
        super(SimbaFeat, self).__init__()
        self.channels = channels

        # Mamba network
        self.mamba = PlainMamba2D(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=channels,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                expand=2,  # Block expansion factor
                default_hw_shape=(30, 30)
            )

    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        
        x1 = rearrange(x1, 'b c h w -> b (h w) c')
        x2 = rearrange(x2, 'b c h w -> b (h w) c')

        x1 = self.mamba(x1)
        x2 = self.mamba(x2)

        x1_final = rearrange(x1, 'b (h w) c -> b c h w', h=h, w=w)
        x2_final = rearrange(x2, 'b (h w) c -> b c h w', h=h, w=w)   

        return x1_final, x2_final

class SimbaFeat_CrossAttn(nn.Module):
    def __init__(self, channels, heads=8, dropout_rate=0.1):
        super(SimbaFeat_CrossAttn, self).__init__()
        self.channels = channels
        self.heads = heads
        self.scale = (self.channels // self.heads) ** -0.5
        self.dropout = nn.Dropout(dropout_rate)

         # Feed-forward network
        self.linear1 = nn.Linear(channels, channels * 4)
        self.linear2 = nn.Linear(channels * 4, channels)

        self.mamba = PlainMamba2D(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=channels,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                expand=2,  # Block expansion factor
                default_hw_shape=(30, 30)
            )

        # Projection layers for self-attention
        self.query_proj = nn.Linear(channels // self.heads, channels // self.heads)
        self.key_proj = nn.Linear(channels // self.heads, channels // self.heads)
        self.value_proj = nn.Linear(channels // self.heads, channels // self.heads)

        self.norm3 = nn.LayerNorm(channels // self.heads)
        self.norm4 = nn.LayerNorm(channels)


    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        seq_len = h * w
        
        x1 = rearrange(x1, 'b c h w -> b (h w) c')
        x2 = rearrange(x2, 'b c h w -> b (h w) c')

        x1 = self.mamba(x1)
        x2 = self.mamba(x2)

        x1_flat = rearrange(x1, 'b n (h c) -> (b h) n c', h=self.heads)
        x2_flat = rearrange(x2, 'b n (h c) -> (b h) n c', h=self.heads)

        # Projection for self-attention
        q1 = self.query_proj(x1_flat)
        k1 = self.key_proj(x1_flat)
        v1 = self.value_proj(x1_flat)

        q2 = self.query_proj(x2_flat)
        k2 = self.key_proj(x2_flat)
        v2 = self.value_proj(x2_flat)

         # Cross-attention
        x1_out = self.norm3(self.dropout(memory_efficient_attention(q1, k2, v2, attn_bias=None, scale=self.scale)) + x1_flat)
        x2_out = self.norm3(self.dropout(memory_efficient_attention(q2, k1, v1, attn_bias=None, scale=self.scale)) + x2_flat)

        x1_out = rearrange(x1_out, '(b h) n c -> b n (h c)', h=self.heads)
        x2_out = rearrange(x2_out, '(b h) n c -> b n (h c)', h=self.heads)

        # Feed-forward network
        x1_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x1_out)))) + x1_out)
        x2_final = self.norm4(self.dropout(self.linear2(F.relu(self.linear1(x2_out)))) + x2_out)

        # Reshape back to BxCxHxW
        x1_final = x1_final.reshape(b, h, w, c).permute(0, 3, 1, 2)
        x2_final = x2_final.reshape(b, h, w, c).permute(0, 3, 1, 2)

        return x1_final, x2_final

if __name__ == '__main__':
    # Example usage
    layer = SimbaFeat_CrossAttn(channels=64).cuda()
    feature1 = torch.rand(10, 64, 30, 30, device="cuda:0")  # BxCxHxW
    feature2 = torch.rand(10, 64, 30, 30, device="cuda:0")
    output1, output2 = layer(feature1, feature2)

    print(output1.shape, output2.shape)
