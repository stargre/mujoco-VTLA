"""Auditable DPO math. Actual production training delegates to LLaMA-Factory."""
def dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected, beta=0.1, variant="standard"):
    import torch.nn.functional as F
    if beta <= 0:
        raise ValueError("beta must be positive")
    chosen = policy_chosen - reference_chosen
    rejected = policy_rejected - reference_rejected
    if variant == "standard":
        logits = beta * (chosen - rejected)
    elif variant == "arxiv_printed":
        # arXiv eq. (2) prints beta on chosen term only. Do not hide discrepancy.
        logits = beta * chosen - rejected
    else:
        raise ValueError("Unknown DPO equation variant")
    return -F.logsigmoid(logits).mean()
