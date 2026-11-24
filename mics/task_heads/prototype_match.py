import torch
import torch.nn.functional as F

def compute_support_prototypes(
    support_features: torch.Tensor,  # (B, K, C, h, w)
    support_masks: torch.Tensor,  # (B, K, H, W) or (B,K,1,H,W)
) -> torch.Tensor:
    B, K, C, h, w = support_features.shape
    if support_masks.dim() == 5:
        support_masks = support_masks.squeeze(2) if support_masks.shape[2] == 1 else support_masks.mean(dim=2)
    support_masks_resized = F.interpolate(
        support_masks.float(), size=(h, w), mode="bilinear", align_corners=False
    )  # (B,K,h,w)

    supp_flat = support_features.view(B, K, C, -1).permute(0, 1, 3, 2)  # (B,K,hw,C)
    supp_flat = F.normalize(supp_flat, dim=-1)
    supp_mask_flat = support_masks_resized.view(B, K, -1)  # (B,K,hw)
    weights = supp_mask_flat.unsqueeze(-1)  # (B,K,hw,1)
    proto = (supp_flat * weights).sum(dim=2) / (weights.sum(dim=2) + 1e-8)  # (B,K,C)
    return F.normalize(proto, dim=-1)


def prototype_matching_from_prototypes(
    query_features: torch.Tensor,  # (B, C, h, w)
    support_prototypes: torch.Tensor,  # (B, K, C)
    target_size=(256, 256),
) -> torch.Tensor:
    sim_map = prototype_similarity_maps_from_prototypes(query_features, support_prototypes)  # (B,K,h,w)
    B, K, h, w = sim_map.shape
    sim_norm = sim_map.view(B * K, 1, h, w)
    logits = F.interpolate(sim_norm, size=target_size, mode="bilinear", align_corners=False)
    return logits.view(B, K, 1, *target_size)


def prototype_similarity_maps_from_prototypes(
    query_features: torch.Tensor,  # (B, C, h, w)
    support_prototypes: torch.Tensor,  # (B, K, C)
) -> torch.Tensor:
    B, K, _ = support_prototypes.shape
    _, _, h, w = query_features.shape
    query_flat = query_features.view(B, query_features.shape[1], -1).transpose(1, 2)  # (B,hw,C)
    query_flat = F.normalize(query_flat, dim=-1)
    sim = torch.einsum("bnc,bkc->bnk", query_flat, support_prototypes)  # (B,hw,K)
    sim_map = sim.permute(0, 2, 1).view(B, K, h, w)  # (B,K,h,w)
    return F.relu(sim_map)


def prototype_matching_segmentation(
    query_features: torch.Tensor,    # (B, C, h, w)
    support_features: torch.Tensor,  # (B, K, C, h, w)
    support_masks: torch.Tensor,     # (B, K, H, W) or (B,K,1,H,W)
    target_size=(256, 256),
):
    proto = compute_support_prototypes(support_features, support_masks)
    return prototype_matching_from_prototypes(query_features, proto, target_size=target_size)
