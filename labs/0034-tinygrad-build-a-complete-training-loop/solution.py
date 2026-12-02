# --- cell 1 ---
from tinygrad import Tensor
from tinygrad.nn.state import get_parameters
from tinygrad.nn.optim import Adam, AdamW
import numpy as np

def batch_loader(arr: np.ndarray, bs: int) -> list[np.ndarray]:
    return [Tensor(arr[i:i+bs]) for i in range(0, arr.shape[0], bs)]

def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    """
    Train a tinygrad model and return per-epoch metrics.

    Steps:
    1. Create optimizer: Adam(get_parameters(model), lr=lr).
    2. For each epoch:
       a. Shuffle training data (Tensor.randperm or numpy shuffle).
       b. Iterate mini-batches: zero_grad -> forward -> loss -> backward -> step.
       c. Set Tensor.training = False, evaluate on val set.
       d. Append {'epoch', 'train_loss', 'val_loss', 'val_accuracy'} to history.
    3. Return the history list.
    """
    history = []
    
    opt = AdamW(get_parameters(model), lr=lr)
    
    X_np = X_train.numpy()
    y_np = y_train.numpy()
    
    for epoch in range(epochs):
        perm = Tensor.randperm(y_train.shape[0]).numpy()
        X_shuffled = X_np[perm]
        y_shuffled = y_np[perm]
        
        epoch_loss, n_batches = 0.0, 0
        
        for mbatch_X, mbatch_y in zip(batch_loader(X_shuffled, batch_size), batch_loader(y_shuffled, batch_size)):
            with Tensor.train():
                opt.zero_grad()
                logits = model(mbatch_X)
                loss = logits.sparse_categorical_crossentropy(mbatch_y)
                loss.backward()
                opt.step()
                
                epoch_loss += float(loss.item())
                n_batches += 1
                
        avg_train_loss = epoch_loss/n_batches
            
        logits = model(X_val)
            
        preds  = logits.argmax(axis=1).numpy()
        val_loss = float(logits.sparse_categorical_crossentropy(y_val).item())
            
        val_acc = float((preds == y_val.numpy()).mean()) 
            
        history.append(
            {
                "epoch": epoch+1,
                "train_loss": avg_train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_acc
            }
        )
    
    return history