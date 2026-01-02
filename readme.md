# CIFAR-10 Image Classification Assignment

## 1. Project Structure
- `main.ipynb`: Main jupyter notebook containing the data pipeline, model architectures, and training logic.
- `best_model.h5`: Saved checkpoint of the best performing model.
- `requirements.txt`: List of necessary Python libraries.

## 2. Training Setup
- **Dataset**: CIFAR-10 (50,000 training images, 10,000 test images).
- **Preprocessing**: Normalization to [0, 1] range and data augmentation (Random Flip, Rotation, Zoom).
- **Optimizer**: Adam with an initial learning rate of 1e-3.
- **Scheduling**: `ReduceLROnPlateau` was used to decrease the learning rate when validation loss stagnated.
- **Reproducibility**: Random seeds were set for TensorFlow, Numpy, and Python Random to ensure consistent results.

## 3. Model Design Decisions
### Baseline Model (Part 1)
Built using the **Sequential API**, consisting of three convolutional blocks. 
- **BatchNorm**: Used after each convolution to stabilize training.
- **Dropout**: Implemented at 25%-50% to prevent overfitting on the small image sizes.

### Improved Model (Part 2 - Option A)
Transitioned to the **Functional API** to implement a **Residual (ResNet) Block**.
- **Decision**: I chose the Residual Block to solve the **vanishing gradient problem**. By adding an identity shortcut connection, the model can pass information and gradients directly through the block, allowing for better optimization.

## 4. Results Comparison
| Model | Test Accuracy | Observations |
| :--- | :--- | :--- |
| **Baseline CNN** | 0.6906 | Fast convergence, stable learning. |
| **ResNet Model** | 0.6480 | Improved architecture; however, requires more than 10 epochs to surpass baseline due to higher complexity. |

## 5. How to Run the Code
1. Install dependencies: `pip install -r requirements.txt`
2. Execute each cell of the jupyter notebook
3. The script will train both models, save checkpoints, and display accuracy/loss curves.