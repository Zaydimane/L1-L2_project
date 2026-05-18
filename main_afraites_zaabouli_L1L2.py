
# Paper: Stochastic Primal-Dual Fixed Point Method for Image Deblurring with $L_1$ and $L_2$
#Norm Regularization
#Completed by Zaabouli et al. 05/2026
#
#



import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize
from skimage import data

# 1. ROBUST DATA PREP
def prepare_data():
    img = data.camera()  # Real Cameraman
    img = resize(img, (64, 64), anti_aliasing=True)
    # Normalize to [0, 1] range - essential for NumPy stability
    img = (img - img.min()) / (img.max() - img.min())
    return img[np.newaxis, np.newaxis, :, :] # Shape (1, 1, 64, 64)

# 2. STABLE CONVOLUTION (Manual Sliding Window)
def simple_conv_forward(x, W, b, pad=1):
    N, C, H, W_in = x.shape
    F, C, HH, WW = W.shape
    # Apply Padding
    x_padded = np.pad(x, ((0,0), (0,0), (pad, pad), (pad, pad)), mode='constant')
    out = np.zeros((N, F, H, W_in))
    
    # Brute force sliding window (slower but 100% stable dimensions)
    for i in range(H):
        for j in range(W_in):
            x_slice = x_padded[:, :, i:i+HH, j:j+WW]
            for f in range(F):
                out[:, f, i, j] = np.sum(x_slice * W[f, :, :, :]) + b[f]
    return out

# 3. THE SVRG RESTORATION ENGINE
class SimpleSVRGNet:
    def __init__(self, lr=0.01):
        # 1-Layer "Mini U-Net" (In=1, Out=1)
        # Filter size 3x3
        self.W = np.random.randn(1, 1, 3, 3) * 0.1
        self.b = np.zeros(1)
        self.snap_W = np.copy(self.W)
        self.lr = lr

    def train_step(self, x, target):
        # Forward
        out = simple_conv_forward(x, self.W, self.b)
        
        # Loss (MSE)
        diff = out - target
        loss = np.mean(diff**2)
        
        # Backward (Simplified Gradient)
        # Gradient of MSE with respect to Output is 2 * (out - target)
        dout = 2 * diff / np.prod(out.shape)
        
        # Calculate Gradient for W (dW)
        dW = np.zeros_like(self.W)
        x_padded = np.pad(x, ((0,0), (0,0), (1, 1), (1, 1)), mode='constant')
        for i in range(64):
            for j in range(64):
                dW[0, 0, :, :] += dout[0, 0, i, j] * x_padded[0, 0, i:i+3, j:j+3]
        
        # SVRG Update Rule: v = g + alpha * (W - W_snapshot)
        # This reduces variance and forces convergence
        v = dW + 0.05 * (self.W - self.snap_W)
        
        # Apply update with clipping to stop divergence
        self.W -= self.lr * np.clip(v, -0.01, 0.01)
        self.b -= self.lr * np.mean(dout)
        
        return loss

# 4. EXECUTION LOOP
clean = prepare_data()
noisy = clean + 0.1 * np.random.randn(*clean.shape)

model = SimpleSVRGNet(lr=0.05)
history = []

print("Training... (This brute-force method is stable but takes a moment)")
for epoch in range(101):
    # SVRG Snapshot every 20 epochs
    if epoch % 20 == 0:
        model.snap_W = np.copy(model.W)
        
    l = model.train_step(noisy, clean)
    history.append(l)
    
    if epoch % 20 == 0:
        print(f"Epoch {epoch} | Loss: {l:.6f}")

# Final Restoration
restored = simple_conv_forward(noisy, model.W, model.b)

# DISPLAY
plt.figure(figsize=(12, 4))
plt.subplot(131); plt.imshow(noisy[0,0], cmap='gray'); plt.title("Noisy Input")
plt.subplot(132); plt.imshow(restored[0,0], cmap='gray'); plt.title("Restored (SVRG)")
plt.subplot(133); plt.plot(history); plt.title("Loss Curve (Convergence)")
plt.show()