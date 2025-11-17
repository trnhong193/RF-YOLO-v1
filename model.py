import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config

class YOLOLite(nn.Module):
    """
    YOLO-Lite architecture cho drone signal detection và classification
    Dựa trên paper: Table II
    """
    
    def __init__(self, config=None):
        super(YOLOLite, self).__init__()
        self.config = config or Config()
        
        S = self.config.GRID_SIZE
        B = self.config.NUM_BOXES
        C = self.config.NUM_CLASSES
        
        # Output channels = B * 5 + C
        # 5 = [confidence, x, y, w, h]
        self.output_channels = B * 5 + C
        
        # Build layers theo Table II trong paper
        self.features = nn.ModuleList()
        
        # Layer 1: Conv2D (C1) + MaxPool (MP)
        # Input: 1 channel (grayscale spectrogram)
        # Output: 16 filters, kernel 3x3, stride 1
        self.features.append(self._make_conv_block(1, 16, 3, 1, 1))
        
        # Layer 2: C2 + MP
        # 16 -> 32 filters
        self.features.append(self._make_conv_block(16, 32, 3, 1, 1))
        
        # Layer 3: C3 + MP
        # 32 -> 64 filters
        self.features.append(self._make_conv_block(32, 64, 3, 1, 1))
        
        # Layer 4: C4 + MP
        # 64 -> 128 filters
        self.features.append(self._make_conv_block(64, 128, 3, 1, 1))
        
        # Layer 5: C5 + MP
        # 128 -> 128 filters
        self.features.append(self._make_conv_block(128, 128, 3, 1, 1))
        
        # Layer 6: C6 (no pooling)
        # 128 -> 256 filters
        self.conv6 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True)
        )
        
        # Layer 7: C7 (1x1 conv)
        # 256 -> 125 filters (sẽ reshape thành S x S x output_channels)
        # Với S=16, B=2, C=10: output = 16*16*(2*5+10) = 16*16*20 = 5120
        # Nhưng paper dùng 125 filters rồi reshape
        
        # Calculate expected output size after all pooling
        # Input: 256x256 -> after 5 max pools (2x2, stride 2): 256/(2^5) = 8x8
        self.final_feature_size = self.config.INPUT_SIZE[0] // (2 ** 5)
        
        # C7: 1x1 convolution
        self.conv7 = nn.Conv2d(256, self.output_channels, kernel_size=1, stride=1, padding=0)
        
        # Fully connected layer để reshape về (S, S, output_channels)
        self.fc = nn.Sequential(
            nn.Linear(
                self.final_feature_size * self.final_feature_size * self.output_channels,
                S * S * self.output_channels
            ),
            nn.Sigmoid()
        )
        
        self._initialize_weights()
    
    def _make_conv_block(self, in_channels, out_channels, kernel_size, stride, padding):
        """Tạo conv block với BatchNorm, LeakyReLU và MaxPool"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
    
    def _initialize_weights(self):
        """Initialize weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (B, 1, H, W)
            
        Returns:
            output: Tensor (B, S, S, output_channels)
        """
        batch_size = x.size(0)
        
        # Pass through convolutional layers
        for layer in self.features:
            x = layer(x)
        
        x = self.conv6(x)
        x = self.conv7(x)
        
        # Flatten
        x = x.view(batch_size, -1)
        
        # Fully connected
        x = self.fc(x)
        
        # Reshape to (B, S, S, output_channels)
        S = self.config.GRID_SIZE
        x = x.view(batch_size, S, S, self.output_channels)
        
        return x


class YOLOLoss(nn.Module):
    """
    YOLO Loss function theo paper
    """
    
    def __init__(self, config=None):
        super(YOLOLoss, self).__init__()
        self.config = config or Config()
        
        self.S = self.config.GRID_SIZE
        self.B = self.config.NUM_BOXES
        self.C = self.config.NUM_CLASSES
        
        # Loss weights
        self.lambda_coord = self.config.LAMBDA_COORD
        self.lambda_noobj = self.config.LAMBDA_NOOBJ
        self.lambda_obj = self.config.LAMBDA_OBJ
        self.lambda_class = self.config.LAMBDA_CLASS
        
    def forward(self, predictions, targets):
        """
        Calculate YOLO loss
        
        Args:
            predictions: Model output (B, S, S, B*5+C)
            targets: Ground truth (B, S, S, B*5+C)
            
        Returns:
            total_loss: Scalar loss value
            loss_dict: Dictionary với các thành phần loss
        """
        batch_size = predictions.size(0)
        
        # Extract components from predictions and targets
        # Format: [conf, x, y, w, h] * B + [class_probs] * C
        
        pred_conf = []
        pred_boxes = []
        target_conf = []
        target_boxes = []
        
        for b in range(self.B):
            start_idx = b * 5
            pred_conf.append(predictions[..., start_idx:start_idx+1])
            pred_boxes.append(predictions[..., start_idx+1:start_idx+5])
            target_conf.append(targets[..., start_idx:start_idx+1])
            target_boxes.append(targets[..., start_idx+1:start_idx+5])
        
        # Class probabilities
        class_offset = self.B * 5
        pred_class = predictions[..., class_offset:]
        target_class = targets[..., class_offset:]
        
        # Object mask (cells that contain objects)
        obj_mask = target_conf[0] > 0  # (B, S, S, 1)
        noobj_mask = target_conf[0] == 0
        
        # Coordinate loss (only for cells with objects)
        coord_loss = 0
        for b in range(self.B):
            if obj_mask.sum() > 0:
                # x, y loss
                xy_loss = F.mse_loss(
                    pred_boxes[b][..., :2][obj_mask.expand_as(pred_boxes[b][..., :2])],
                    target_boxes[b][..., :2][obj_mask.expand_as(target_boxes[b][..., :2])],
                    reduction='sum'
                )
                
                # w, h loss (square root như trong paper)
                pred_wh = pred_boxes[b][..., 2:4]
                target_wh = target_boxes[b][..., 2:4]
                
                # Clamp để tránh negative values
                pred_wh = torch.clamp(pred_wh, min=0)
                target_wh = torch.clamp(target_wh, min=0)
                
                wh_loss = F.mse_loss(
                    torch.sqrt(pred_wh[obj_mask.expand_as(pred_wh)] + 1e-6),
                    torch.sqrt(target_wh[obj_mask.expand_as(target_wh)] + 1e-6),
                    reduction='sum'
                )
                
                coord_loss += (xy_loss + wh_loss)
        
        coord_loss = self.lambda_coord * coord_loss / batch_size
        
        # Confidence loss
        # Object confidence loss
        obj_conf_loss = 0
        for b in range(self.B):
            if obj_mask.sum() > 0:
                obj_conf_loss += F.mse_loss(
                    pred_conf[b][obj_mask],
                    target_conf[b][obj_mask],
                    reduction='sum'
                )
        
        obj_conf_loss = self.lambda_obj * obj_conf_loss / batch_size
        
        # No-object confidence loss
        noobj_conf_loss = 0
        for b in range(self.B):
            if noobj_mask.sum() > 0:
                noobj_conf_loss += F.mse_loss(
                    pred_conf[b][noobj_mask],
                    target_conf[b][noobj_mask],
                    reduction='sum'
                )
        
        noobj_conf_loss = self.lambda_noobj * noobj_conf_loss / batch_size
        
        # Classification loss (only for cells with objects)
        class_loss = 0
        if obj_mask.sum() > 0:
            # Expand obj_mask to match class dimensions
            obj_mask_expanded = obj_mask.expand_as(pred_class)
            
            class_loss = F.mse_loss(
                pred_class[obj_mask_expanded],
                target_class[obj_mask_expanded],
                reduction='sum'
            )
            class_loss = self.lambda_class * class_loss / batch_size
        
        # Total loss
        total_loss = coord_loss + obj_conf_loss + noobj_conf_loss + class_loss
        
        loss_dict = {
            'total_loss': total_loss.item(),
            'coord_loss': coord_loss.item(),
            'obj_conf_loss': obj_conf_loss.item(),
            'noobj_conf_loss': noobj_conf_loss.item(),
            'class_loss': class_loss.item()
        }
        
        return total_loss, loss_dict


def compute_iou(box1, box2):
    """
    Tính IoU giữa hai bounding boxes
    
    Args:
        box1, box2: Boxes format [x_center, y_center, width, height]
        
    Returns:
        iou: IoU value
    """
    # Convert to [x1, y1, x2, y2]
    box1_x1 = box1[..., 0:1] - box1[..., 2:3] / 2
    box1_y1 = box1[..., 1:2] - box1[..., 3:4] / 2
    box1_x2 = box1[..., 0:1] + box1[..., 2:3] / 2
    box1_y2 = box1[..., 1:2] + box1[..., 3:4] / 2
    
    box2_x1 = box2[..., 0:1] - box2[..., 2:3] / 2
    box2_y1 = box2[..., 1:2] - box2[..., 3:4] / 2
    box2_x2 = box2[..., 0:1] + box2[..., 2:3] / 2
    box2_y2 = box2[..., 1:2] + box2[..., 3:4] / 2
    
    # Intersection area
    inter_x1 = torch.max(box1_x1, box2_x1)
    inter_y1 = torch.max(box1_y1, box2_y1)
    inter_x2 = torch.min(box1_x2, box2_x2)
    inter_y2 = torch.min(box1_y2, box2_y2)
    
    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * \
                 torch.clamp(inter_y2 - inter_y1, min=0)
    
    # Union area
    box1_area = (box1_x2 - box1_x1) * (box1_y2 - box1_y1)
    box2_area = (box2_x2 - box2_x1) * (box2_y2 - box2_y1)
    union_area = box1_area + box2_area - inter_area
    
    iou = inter_area / (union_area + 1e-6)
    
    return iou