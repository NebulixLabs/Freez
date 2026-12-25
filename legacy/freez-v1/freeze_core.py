"""Freeze: Frozen Parameter Memory with LoRA adapters for Anthracite.

Freeze stores facts as frozen LoRA adapters (slices). On query:
1. Route to relevant slice(s)
2. If slice not trained, train it on-demand from Freeze data
3. Use adapted model for inference

This enables a small model (15M) to access large knowledge (1000s of facts)
with only ~900K extra frozen params (6% of model).
"""
import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

from anthracite.model import build_model, LoRAPair, Block, RMSNorm


class FreezeSlice(nn.Module):
    """A single Freeze slice: LoRA adapters for specific knowledge domain."""
    
    def __init__(self, d_model: int, rank: int = 16, alpha: float = 16.0, 
                 target_layers: List[int] = None, slice_id: int = 0):
        super().__init__()
        self.slice_id = slice_id
        self.d_model = d_model
        self.rank = rank
        self.target_layers = target_layers or list(range(5))  # all 5 layers by default
        self.is_trained = False
        self.training_step = 0
        
        # LoRA adapters for attention and FFN in each target layer
        # We'll inject these into the model's forward pass
        self.adapters = nn.ModuleDict()
        for layer_idx in self.target_layers:
            self.adapters[f"layer_{layer_idx}_attn"] = LoRAPair(d_model, d_model, rank, alpha)
            self.adapters[f"layer_{layer_idx}_ffn"] = LoRAPair(d_model, d_model, rank, alpha)
        
        # Metadata
        self.fact_count = 0
        self.category = ""
        self.keywords = []
    
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
    
    def freeze(self):
        """Freeze all parameters (for storage)."""
        for p in self.parameters():
            p.requires_grad_(False)
    
    def unfreeze(self):
        """Unfreeze for training."""
        for p in self.parameters():
            p.requires_grad_(True)
    
    def get_adapters_for_layer(self, layer_idx: int) -> Tuple[Optional[LoRAPair], Optional[LoRAPair]]:
        """Get (attn_adapter, ffn_adapter) for a layer."""
        if layer_idx not in self.target_layers:
            return None, None
        return (self.adapters.get(f"layer_{layer_idx}_attn"),
                self.adapters.get(f"layer_{layer_idx}_ffn"))


class FreezeMemory(nn.Module):
    """Freeze memory bank: manages multiple knowledge slices."""
    
    def __init__(self, d_model: int, num_slices: int = 8, rank: int = 16, 
                 slices_per_category: Dict[str, int] = None):
        super().__init__()
        self.d_model = d_model
        self.num_slices = num_slices
        self.rank = rank
        
        # Default slice allocation
        if slices_per_category is None:
            slices_per_category = {
                "geography": 2,
                "science": 2,
                "history": 1,
                "technology": 1,
                "mathematics": 1,
                "literature": 1,
                "biology": 1,
                "astronomy": 1,
                "arithmetic": 1,
            }
        
        self.slices = nn.ModuleList()
        self.slice_categories = []
        slice_id = 0
        
        for category, count in slices_per_category.items():
            for _ in range(count):
                if slice_id >= num_slices:
                    break
                slice = FreezeSlice(d_model, rank=rank, slice_id=slice_id)
                slice.category = category
                self.slices.append(slice)
                self.slice_categories.append(category)
                slice_id += 1
        
        # Router: simple keyword-based routing (can be learned later)
        self.keyword_index = defaultdict(list)
        self.fact_data = {}  # slice_id -> list of (question, answer)
        
        # Training state
        self.active_slices = set()
        self.training_history = []
    
    def load_fact_data(self, freeze_data_path: str):
        """Load facts from JSON and build keyword index."""
        with open(freeze_data_path, 'r') as f:
            data = json.load(f)
        
        for fact in data["facts"]:
            slice_id = self._route_fact(fact)
            if slice_id not in self.fact_data:
                self.fact_data[slice_id] = []
            self.fact_data[slice_id].append((fact["question"], fact["answer"]))
            
            # Build keyword index
            for word in fact["question"].lower().split():
                if len(word) > 3:
                    self.keyword_index[word].append(slice_id)
            
            self.slices[slice_id].fact_count += 1
            self.slices[slice_id].category = fact["category"]
            # Extract keywords
            self.slices[slice_id].keywords = list(set(
                w for w in fact["question"].lower().split() if len(w) > 3
            ))
        
        print(f"Loaded facts into {len(self.fact_data)} slices")
        for sid, facts in self.fact_data.items():
            print(f"  Slice {sid} ({self.slice_categories[sid]}): {len(facts)} facts")
    
    def _route_fact(self, fact: dict) -> int:
        """Route fact to appropriate slice by category."""
        category = fact["category"]
        for i, cat in enumerate(self.slice_categories):
            if cat == category:
                return i
        return 0  # fallback
    
    def route_query(self, query: str) -> List[int]:
        """Route query to relevant slice IDs based on keywords."""
        query_words = query.lower().split()
        scores = defaultdict(int)
        for word in query_words:
            if word in self.keyword_index:
                for sid in self.keyword_index[word]:
                    scores[sid] += 1
        
        if not scores:
            return []  # no relevant slice
        
        # Return top slices by score
        sorted_slices = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [sid for sid, _ in sorted_slices[:2]]  # top 2
    
    def get_training_data(self, slice_id: int, max_samples: int = 100) -> List[Tuple[str, str]]:
        """Get training data for a slice."""
        if slice_id not in self.fact_data:
            return []
        return self.fact_data[slice_id][:max_samples]
    
    def mark_trained(self, slice_id: int, steps: int):
        """Mark slice as trained."""
        self.slices[slice_id].is_trained = True
        self.slices[slice_id].training_step = steps
        self.active_slices.add(slice_id)
        self.training_history.append({
            "slice_id": slice_id,
            "category": self.slice_categories[slice_id],
            "steps": steps,
            "fact_count": self.slices[slice_id].fact_count
        })
    
    def total_frozen_params(self) -> int:
        return sum(s.param_count() for s in self.slices)
    
    def active_params(self) -> int:
        return sum(self.slices[sid].param_count() for sid in self.active_slices)


class FreezeModel(nn.Module):
    """Anthracite model with Freeze memory integration."""
    
    def __init__(self, base_model, freeze_memory: FreezeMemory):
        super().__init__()
        self.base_model = base_model
        self.freeze = freeze_memory
        
        # Freeze base model params (we only train Freeze adapters)
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        
        # Freeze adapters are initially frozen
        for slice in self.freeze.slices:
            slice.freeze()
    
    def forward(self, idx, n_loops=None, use_freeze: bool = True, **kw):
        """Forward pass with optional Freeze adapter injection."""
        if not use_freeze or len(self.freeze.active_slices) == 0:
            return self.base_model(idx, n_loops=n_loops, **kw)
        
        # We need to inject adapters during forward pass
        # This is done by temporarily modifying the base model's blocks
        return self._forward_with_freeze(idx, n_loops=n_loops, **kw)
    
    def _forward_with_freeze(self, idx, n_loops=None, **kw):
        """Forward pass with Freeze adapters injected."""
        # Get active adapters
        active_adapters = {}
        for sid in self.freeze.active_slices:
            slice = self.freeze.slices[sid]
            for layer_idx in slice.target_layers:
                attn_ad, ffn_ad = slice.get_adapters_for_layer(layer_idx)
                if attn_ad and ffn_ad:
                    active_adapters[(layer_idx, 'attn')] = attn_ad
                    active_adapters[(layer_idx, 'ffn')] = ffn_ad
        
        if not active_adapters:
            return self.base_model(idx, n_loops=n_loops, **kw)
        
        # Hook into base model's forward
        T = idx.size(1)
        x = self.base_model.tok(idx)
        
        # Ensure rope cache
        if self.base_model.rope_cos.size(0) < T:
            from anthracite.model import rope_cache
            cos, sin = rope_cache(T, self.base_model.d // self.base_model.blocks[0].n_heads)
            self.base_model.rope_cos, self.base_model.rope_sin = cos.to(idx.device), sin.to(idx.device)
        
        for i, block in enumerate(self.base_model.blocks):
            # Get adapters for this layer
            attn_adapter = active_adapters.get((i, 'attn'))
            ffn_adapter = active_adapters.get((i, 'ffn'))
            
            # Block forward with adapters
            h = block.ln1(x)
            q = block.qn(block.wq(h).view(*h.shape[:2], block.n_heads, block.head_dim).transpose(1, 2))
            k = block.kn(block.wk(h).view(*h.shape[:2], block.n_heads, block.head_dim).transpose(1, 2))
            v = block.wv(h).view(*h.shape[:2], block.n_heads, block.head_dim).transpose(1, 2)
            
            from anthracite.model import apply_rope
            q, k = apply_rope(q, self.base_model.rope_cos, self.base_model.rope_sin), \
                   apply_rope(k, self.base_model.rope_cos, self.base_model.rope_sin)
            
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = block.wo(y.transpose(1, 2).contiguous().view(*h.shape[:2], block.d))
            
            # Inject attention adapter
            if attn_adapter is not None:
                attn = attn + attn_adapter(h)
            
            x = x + attn
            
            h2 = block.ln2(x)
            ff = block.wd(F.silu(block.wg(h2)) * block.wu(h2))
            
            # Inject FFN adapter
            if ffn_adapter is not None:
                ff = ff + ffn_adapter(h2)
            
            x = x + ff
        
        return self.base_model.head(self.base_model.ln_f(x))
    
    def generate(self, prompt: str, tokenizer, max_new_tokens: int = 64, **gen_kwargs):
        """Generate with Freeze routing."""
        from anthracite.generate import generate_chat
        return generate_chat(self, tokenizer, prompt, max_new_tokens=max_new_tokens, **gen_kwargs)


def train_freeze_slice(freeze_model: FreezeModel, slice_id: int, 
                       tokenizer, device: str = "cpu",
                       steps: int = 50, lr: float = 1e-3, 
                       batch_size: int = 4) -> dict:
    """Train a specific Freeze slice on its fact data."""
    freeze = freeze_model.freeze
    slice = freeze.slices[slice_id]
    
    # Get training data
    train_data = freeze.get_training_data(slice_id)
    if not train_data:
        return {"error": "No training data for slice"}
    
    # Unfreeze this slice
    slice.unfreeze()
    slice.is_trained = False
    
    # Optimizer for this slice only
    opt = torch.optim.AdamW(slice.parameters(), lr=lr, weight_decay=0.01)
    
    # Training loop
    slice.train()
    total_loss = 0
    num_batches = 0
    
    for step in range(steps):
        # Sample batch
        batch = random.sample(train_data, min(batch_size, len(train_data)))
        
        opt.zero_grad()
        batch_loss = 0
        
        for question, answer in batch:
            # Format as chat
            prompt = f"<|user|>\n{question}\n<|assistant|>\n"
            full = prompt + answer + "<|end|>"
            
            ids = tokenizer.encode(full, add_special_tokens=False).ids
            if len(ids) > 128:
                ids = ids[:128]
            
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            
            # Forward with only this slice active
            with torch.cuda.amp.autocast(enabled=device == "cuda"):
                # Temporarily activate only this slice
                old_active = freeze_model.freeze.active_slices.copy()
                freeze_model.freeze.active_slices = {slice_id}
                
                logits = freeze_model(x)
                
                freeze_model.freeze.active_slices = old_active
                
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            
            batch_loss += loss.item()
            loss.backward()
        
        torch.nn.utils.clip_grad_norm_(slice.parameters(), 1.0)
        opt.step()
        
        total_loss += batch_loss / len(batch)
        num_batches += 1
    
    # Freeze again
    slice.freeze()
    freeze.mark_trained(slice_id, steps)
    
    return {
        "slice_id": slice_id,
        "category": freeze.slice_categories[slice_id],
        "avg_loss": total_loss / num_batches,
        "steps": steps,
        "facts_trained": len(train_data)
    }


def on_demand_freeze_train(freeze_model: FreezeModel, query: str, 
                           tokenizer, device: str = "cpu") -> dict:
    """Train relevant Freeze slices on-demand for a query."""
    slice_ids = freeze_model.freeze.route_query(query)
    
    if not slice_ids:
        return {"routed": False, "message": "No relevant Freeze slice"}
    
    results = []
    for sid in slice_ids:
        slice = freeze_model.freeze.slices[sid]
        if not slice.is_trained:
            print(f"[Freeze] Training slice {sid} ({freeze_model.freeze.slice_categories[sid]}) on-demand...")
            result = train_freeze_slice(freeze_model, sid, tokenizer, device, steps=30)
            results.append(result)
        else:
            results.append({"slice_id": sid, "already_trained": True})
    
    return {"routed": True, "slices": slice_ids, "results": results}


# Import random at top
import random
