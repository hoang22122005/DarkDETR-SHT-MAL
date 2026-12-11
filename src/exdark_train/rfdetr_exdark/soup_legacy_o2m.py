from __future__ import annotations
import math
from typing import Optional,List,Dict,Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

def box_cxcywh_to_xyxy(x: torch.Tensor) -> torch.Tensor:
    """Chuyển đổi bounding boxes từ định dạng (cx, cy, w, h) sang (x1, y1, x2, y2)."""
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)

def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Tính chuẩn xác ma trận IoU và Generalized IoU (GIoU) giữa 2 tập hộp (xyxy).
    boxes1: (N, 4)
    boxes2: (M, 4)
    Trả về: (iou (N, M), giou (N, M))
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0.0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0.0)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2 - inter
    iou = inter / (union + 1e-7)

    c_lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    c_rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])
    c_wh = (c_rb - c_lt).clamp(min=0.0)
    c_area = c_wh[:, :, 0] * c_wh[:, :, 1]

    giou = iou - (c_area - union) / (c_area + 1e-7)
    return iou, giou

class HybridO2MAuxiliaryLoss(nn.Module):
    """
    DEIM Illumination-Adaptive Hybrid One-to-Many (O2M) Auxiliary Matching Loss.
    
    Phục vụ Giả thuyết H_V2_06 (Tài khoản Kaggle: ongphng - Slot 2).
    Can thiệp: Auxiliary_Matching_Loss.
    
    Toán học & Cơ chế:
    1. Nhánh One-to-Many: Mỗi GT box được ghép Top-K (K=3) queries có chi phí matching tối ưu nhất
       để bơm tín hiệu gradient dương tính, giải tỏa nạn đói mẫu dương trong ExDark.
    2. Độ đo ghép cặp kết hợp:
       M_ij = (p_{i, c_j})^0.4 * (IoU(box_i, box_j))^0.6
    3. Trọng số thích ứng độ tối toàn cục:
       w_dark = clamp(1.2 - 0.4 * E_bar, 0.8, 1.2), với E_bar = (1/HW) sum max(R, G, B)
    4. Lịch trình Cosine Warmup-then-Decay:
       - 0 -> T_warm: omega(t) tăng từ 0.0 lên 1.0 theo Cosine
       - T_warm -> T_decay: omega(t) = 1.0
       - T_decay -> T_total: omega(t) giảm từ 1.0 về 0.0 theo Cosine
    5. Khi t=0: omega(0) = 0.0 -> loss = 0.0, Zero-Init Identity tuyệt đối.
    6. Khi eval() hoặc sau T_total: loss = 0.0, 0 tham số mới, 0 latency, 0 NMS khi suy luận!
    7. Chống bẫy clamp:
       lambda_o2m(t) = lambda_0 * omega(t) * w_dark * (1.0 + 0.2 * tanh(gate_o2m))
       Đạo hàm d(lambda)/d(gate_o2m) > 0 khắp trục số thực, không bao giờ bị nghẽn!
    """
    def __init__(
        self,
        top_k: int = 3,
        lambda_0: float = 0.35,
        warmup_steps: int = 500,
        decay_start_steps: int = 2000,
        total_steps: int = 2500
    ):
        super().__init__()
        self.top_k = top_k
        self.lambda_0 = lambda_0
        self.warmup_steps = warmup_steps
        self.decay_start_steps = decay_start_steps
        self.total_steps = total_steps

        # Cổng học được khởi tạo 0.0
        self.gate_o2m = nn.Parameter(torch.zeros(1))
        self.register_buffer("_train_step", torch.tensor(0, dtype=torch.long))

        # Buffer RGB ImageNet phục vụ tính toán E_bar
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def reset_zero_identity(self):
        """Khôi phục trạng thái step 0 và Zero-Init Identity."""
        self._train_step.zero_()
        self.gate_o2m.data.zero_()

    def step_training(self):
        """Tăng bộ đếm huấn luyện sau mỗi optimizer step."""
        self._train_step.add_(1)

    def get_omega(self, current_step: Optional[int] = None) -> float:
        """Tính hệ số lịch trình omega(t) Cosine Warmup-then-Decay."""
        if current_step is None:
            s = self._train_step.item()
        else:
            s = float(current_step)

        if s <= 0:
            return 0.0
        elif s < self.warmup_steps:
            return 0.5 * (1.0 - math.cos(math.pi * s / self.warmup_steps))
        elif s <= self.decay_start_steps:
            return 1.0
        elif s <= self.total_steps:
            rem = self.total_steps - self.decay_start_steps
            return 0.5 * (1.0 + math.cos(math.pi * (s - self.decay_start_steps) / max(1, rem)))
        else:
            return 0.0

    def compute_dark_weight(self, images: Optional[torch.Tensor] = None) -> float:
        """Tính trọng số thích ứng độ tối w_dark in [0.8, 1.2]."""
        if images is None:
            return 1.0
        with torch.no_grad():
            if images.dim() == 4 and images.size(1) == 3:
                if images.min() < -0.1:
                    img_raw = torch.clamp(images * self.rgb_std + self.rgb_mean, 0.0, 1.0)
                else:
                    img_raw = torch.clamp(images, 0.0, 1.0)
                e_bar = img_raw.max(dim=1)[0].mean().item()
            else:
                e_bar = images.mean().item()
            return max(0.8, min(1.2, 1.2 - 0.4 * e_bar))

    def forward(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        images: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        pred_logits: (B, N, C)
        pred_boxes: (B, N, 4) in cxcywh chuẩn hóa [0, 1]
        targets: danh sách dict gồm 'boxes' (M, 4) và 'labels' (M,)
        images: tùy chọn (B, 3, H, W)
        """
        if not self.training:
            return torch.tensor(0.0, device=pred_logits.device)

        omega = self.get_omega()
        w_dark = self.compute_dark_weight(images)
        mod_factor = 1.0 + 0.2 * torch.tanh(self.gate_o2m)
        lambda_val = self.lambda_0 * omega * w_dark * mod_factor

        # Tại step 0 (omega == 0.0): Bảo toàn Zero-Init Identity
        if omega == 0.0:
            return lambda_val * torch.tensor(0.0, device=pred_logits.device)

        B, N, C = pred_logits.shape
        total_cls_loss = torch.tensor(0.0, device=pred_logits.device)
        total_box_loss = torch.tensor(0.0, device=pred_logits.device)
        total_giou_loss = torch.tensor(0.0, device=pred_logits.device)
        num_gt_total = 0

        for b in range(B):
            tgt = targets[b]
            gt_boxes = tgt["boxes"]   # (M, 4)
            gt_labels = tgt["labels"] # (M,)
            M = len(gt_labels)
            if M == 0:
                continue

            pb_xyxy = box_cxcywh_to_xyxy(pred_boxes[b])
            gb_xyxy = box_cxcywh_to_xyxy(gt_boxes)

            iou, giou = generalized_box_iou(pb_xyxy, gb_xyxy)  # (N, M)
            probs = torch.sigmoid(pred_logits[b])              # (N, C)

            for j in range(M):
                c = gt_labels[j].item()
                p_c = probs[:, c]
                m_score = (p_c + 1e-6) ** 0.4 * (torch.clamp(iou[:, j], min=1e-6)) ** 0.6
                k = min(self.top_k, N)
                topk_idx = torch.topk(m_score, k=k).indices

                p_sel = p_c[topk_idx]
                cls_loss = -0.25 * ((1.0 - p_sel) ** 2.0) * torch.log(p_sel.clamp(min=1e-7))
                total_cls_loss = total_cls_loss + cls_loss.sum()

                l1_loss = F.l1_loss(
                    pred_boxes[b, topk_idx],
                    gt_boxes[j].unsqueeze(0).expand(k, -1),
                    reduction="sum"
                )
                total_box_loss = total_box_loss + l1_loss

                giou_sel = giou[topk_idx, j]
                giou_loss = (1.0 - giou_sel).sum()
                total_giou_loss = total_giou_loss + giou_loss

                num_gt_total += k

        if num_gt_total > 0:
            loss_aux = (total_cls_loss + 5.0 * total_box_loss + 2.0 * total_giou_loss) / num_gt_total
        else:
            loss_aux = torch.tensor(0.0, device=pred_logits.device)

        return lambda_val * loss_aux

