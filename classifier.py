#1 build network
#2 define functions
#3 preprocess data
#4 train
#5 enter path to JPGimage

'''
MAKE ARRAYS FOR DIFFERENT VALUES/OPTIONS OF EACH HYPER PAR OF THE MODEL.
THEN ITERATE THROUGH ALL THESE COMBINATIONS AND GATHER DATA.
HOW LONG DID IT TRAIN?
HOW FAST DID IT CONVERGE?
HOW WELL DID IT TEST?
'''

import torch
import torch.nn as nn
from torchvision import datasets
from matplotlib.pyplot import imshow
import matplotlib.pyplot as plt
import numpy as np
import random
import time
import torchvision
import copy

MAX_TIME = 180
class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

def format_elapsed_time(seconds):
    """Format time in seconds to a readable format based on duration."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds // 60
        sec = seconds % 60
        return f"{int(minutes)}m {sec:.2f}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        sec = seconds % 60
        return f"{int(hours)}h {int(minutes)}m {sec:.2f}s"

# data hyper parameters
DATA_DIR = "."

'''
1. LOAD DATA TO TRAIN THE NETWORK
'''
def return_data_loaders(batch_size):
    # Get the data: make test and train set
    train_mnist = datasets.FashionMNIST(DATA_DIR, train=True, download=False)
    test_mnist = datasets.FashionMNIST(DATA_DIR, train=False, download=False)
    X_train = train_mnist.data.float()
    y_train = train_mnist.targets
    X_test = test_mnist.data.float()
    y_test = test_mnist.targets


    # Create VALIDATION from train
    test_size = X_test.shape[0]
    train_size = X_train.shape[0]
    indices = np.random.choice(train_size, test_size, replace=False)
    X_valid = X_train[indices]
    y_valid = y_train[indices]
    X_train = np.delete(X_train, indices, axis=0)
    y_train = np.delete(y_train, indices, axis=0)

    # Reshape and wrap in datasets
    X_train = X_train.reshape(-1, 28*28)
    X_valid = X_valid.reshape(-1, 28*28)
    X_test = X_test.reshape(-1, 28*28)
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    val_dataset = torch.utils.data.TensorDataset(X_valid, y_valid)
    test_dataset = torch.utils.data.TensorDataset(X_test, y_test)

    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


'''
2. DEFINE THE NETWORK
'''
class FeedForwardNeuralNetModel(nn.Module):
    def __init__(self, input_dim, output_dim, depth, width, dropout_rate, internal_g = nn.ReLU()):
        ''' Width is an array of length depth. It gives the width for each layer. '''

        super(FeedForwardNeuralNetModel, self).__init__()

        # MAKE FULLY CONNECTED LAYERS self.fc{n}
        # First layer: from input to first hidden layer
        setattr(self, f"fc1", nn.Linear(input_dim, width[0]))
        # Middle layers: hidden layers between input+2 and output-2
        for i in range(1, depth):
            setattr(self, f"fc{i+1}", nn.Linear(width[i-1], width[i])) 
        # Final layer: from last hidden layer to output
        setattr(self, f"fc{depth+1}", nn.Linear(width[depth-1], output_dim))
        
        # chosen activation for layers (relu by default)
        self.internal_g = internal_g
        
        self.depth = depth
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, X):
        X = self.dropout(X) #applied wehn .train()
        # Pass through first layer and activation
        X = getattr(self, "fc1")(X)
        X = self.internal_g(X)

        # Pass through middle layers with activation
        for i in range(2, self.depth + 1):
            X = getattr(self, f"fc{i}")(X)
            X = self.internal_g(X)
        
        # Pass through output layer (no activation because CrossEntropyLoss already does it)
        X = getattr(self, f"fc{self.depth+1}")(X)
        
        return X

'''
3. TRAIN THE NETWORK
'''
def validate_nn(model, loader):     
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        outputs = model(images)
        _, predicted = torch.max(outputs, -1)
        total += labels.size(0)
        correct += (predicted == labels).sum()
    accuracy = 100 * correct.item() / total
    return accuracy

def test_nn(model, test_loader):
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total

def train_nn(train_loader, val_loader, num_epochs, model, optimizer, loss_function, file):
    total_step = len(train_loader)
    start_time = time.time()

    best_val_accuracy = 0.0
    best_model_state = None

    for epoch in range(num_epochs):
        for i, (images, lables) in enumerate(train_loader):
            model.train()
            optimizer.zero_grad()

            '''FORWARD'''
            outputs = model(images)
            loss = loss_function(outputs, lables)

            '''BACKWARD'''
            loss.backward()
            optimizer.step()

            '''PROGRESS UPDATE'''
            elapsed_time = time.time() - start_time
            elapsed_time_str = format_elapsed_time(elapsed_time)

            valid_accuracy = validate_nn(model, val_loader)
            if valid_accuracy > best_val_accuracy:
                    best_val_accuracy = valid_accuracy
                    best_model_state = copy.deepcopy(model.state_dict())

            update = 'E({}/{}) S({}/{}) L({:.4f}) V({}%) T({})'.format(
                epoch+1, num_epochs,
                i+1, total_step, loss.item(),
                valid_accuracy,
                elapsed_time_str
            ) +'\n' 
            # file.write(update) # E(1/10) S(1) L(13.4873) V(16.12%) T(time)
            if (i+1) % 50 == 0: print(update)
            if (elapsed_time>MAX_TIME): break
        if (elapsed_time>MAX_TIME): break
    model.load_state_dict(best_model_state)

def main():
    print(f"Making model (maximum allowed training time {MAX_TIME}s)...\n\n")

    # MODEL CONSTANTS, DETERMINED BY TRIALS AND TESTING
    BATCH_SIZE = 256
    NUM_EPOCHS = 16
    train_loader, val_loader, test_loader = return_data_loaders(BATCH_SIZE)

    INPUT_DIM = 28*28        # Dimension of X
    OUTPUT_DIM = 10          # Amount of output classes
    DEPTH = 2                # Amount of hidden layers
    WIDTH = [1024,1024]      # Width of each hidden layer

    DROPOUT_RATE = 0.1       # Regularization on nn
    ACTIVATION = nn.LeakyReLU(negative_slope=0.1)   # Activation function for hidden layers, nn.ReLU(), nn.LeakyReLU(), nn.Sigmoid()

    LEARNING_RATE = 0.001
    LOSS_FUNCTION = nn.CrossEntropyLoss() # note, dont use NLL loss. CEL = NLL + softmax, so CEL includes NLL anyway
    model = FeedForwardNeuralNetModel(
    input_dim = INPUT_DIM,
    output_dim = OUTPUT_DIM,
    depth = DEPTH,
    width = WIDTH,
    dropout_rate = DROPOUT_RATE,
    internal_g = ACTIVATION
    )
    OPTIMIZER = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    descriptor = f"""
        ================ Experiment Configuration ================
        Batch Size       : {BATCH_SIZE}
        Depth            : {DEPTH}
        Width            : {WIDTH}
        Dropout Rate     : {DROPOUT_RATE}
        Activation       : {ACTIVATION}
        Learning Rate    : {LEARNING_RATE}
        Optimizer        : {OPTIMIZER.__class__.__name__}
        Loss Function    : {LOSS_FUNCTION}
        Training Epochs  : {NUM_EPOCHS}
        ==========================================================
        """

    filename = f"training.txt"   
    with open(filename, 'w') as file: 

        # file.write(descriptor)
        print("MODEL:", descriptor)

        # file.write("TRAINING\n")   
        print("TRAINING...")
        train_nn(train_loader, val_loader, NUM_EPOCHS, model, OPTIMIZER, LOSS_FUNCTION, file) 

        # file.write("TESTING\n") 
        print("TESTING...")
        testing_data = test_nn(model, test_loader)

        # file.write(f"\t accuracy = {testing_data}%") 
        print(f"\t accuracy = {testing_data}%") 

    jpg_path = input("Please enter a filepath: ")
    img = torchvision.io.read_image(jpg_path, mode=torchvision.io.ImageReadMode.GRAY)
    img = img.squeeze() # Convert from (1,28,28) tensor to (28,28) tensor
    img = torchvision.transforms.functional.resize(img, [28,28])
    img = img.view(-1,28*28).float()

    # Get the raw logits from the model
    output = model(img)
    # Get the predicted class index (position of maximum value)
    _, predicted_idx = torch.max(output, 1)
    guess = predicted_idx.item()
    print("Classifier: ", class_names[guess])

if __name__ == "__main__":
    main()
