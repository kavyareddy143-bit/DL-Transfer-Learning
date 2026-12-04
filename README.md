# DL- Developing a Neural Network Classification Model using Transfer Learning

## AIM
To develop an image classification model using transfer learning with VGG19 architecture for the given dataset.

## Problem Statement and Dataset
Include the problem statement and Dataset


## Neural Network Model
<img width="1092" height="787" alt="image" src="https://github.com/user-attachments/assets/555bd731-5a89-4abe-bd0b-4fe0282b500a" />


## DESIGN STEPS
### STEP 1: Load and Preprocess Data


### STEP 2:  Load Pretrained Model and Modify for Transfer Learning 
 


### STEP 3:  Train the Model



### STEP 4: Test the Model and Compute Confusion Matrix & Classification Report



### STEP 5: Predict on a Single Image and Display It



### STEP 6: Run the program





## PROGRAM

### Name: Annapureddy kavya

### Register Number: 212225240011

```python
# Load Pretrained Model and Modify for Transfer Learning
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision import models, datasets
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize images for pre-trained model input
    transforms.ToTensor(),
    #transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # Standard normalization for pre-trained models
])
dataset_path = "./data/dataset/"
train_dataset = datasets.ImageFolder(root=f"{dataset_path}/train", transform=transform)
test_dataset = datasets.ImageFolder(root=f"{dataset_path}/test", transform=transform)
def show_sample_images(dataset, num_images=5):
    fig, axes = plt.subplots(1, num_images, figsize=(5, 5))
    for i in range(num_images):
        image, label = dataset[i]
        image = image.permute(1, 2, 0)  # Convert tensor format (C, H, W) to (H, W, C)
        axes[i].imshow(image)
        axes[i].set_title(dataset.classes[label])
        axes[i].axis("off")
    plt.show()
show_sample_images(train_dataset)
print(f"Total number of training samples: {len(train_dataset)}")

# Get the shape of the first image in the dataset
first_image, label = train_dataset[0]
print(f"Shape of the first image: {first_image.shape}")
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
model = models.vgg19(
     weights=models.VGG19_Weights.DEFAULT
)
print(model)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
from torchsummary import summary
# Print model summary
summary(model, input_size=(3, 224, 224))
# Modify the final fully connected layer to match the dataset classes

num_classes = len(train_dataset.classes)
in_features = model.classifier[6].in_features
model.classifier[6] = nn.Linear(
    in_features, num_classes
)
print("Number of classes:", num_classes)
print("Class names:", train_dataset.classes)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
summary(model, input_size=(3, 224, 224))
for param in model.features.parameters():
    param.requires_grad = False 
# Include the Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    model.classifier.parameters(),
    lr=0.001
)


# Train the model
def train_model(model, train_loader,test_loader,num_epochs=10):
    train_losses = []
    val_losses = []
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)
        # Validation phase
        model.eval()
        val_running_loss = 0.0
        with torch.no_grad():
          for images, labels in test_loader:
              images = images.to(device)
              labels = labels.to(device)
              outputs = model(images)
              loss = criterion(outputs, labels)
              val_running_loss += loss.item()
        val_loss = val_running_loss / len(test_loader)
        val_losses.append(val_loss)
    # Write your code here
      
        # Compute validation loss
        # Write your code here

        print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_losses[-1]:.4f}, Validation Loss: {val_losses[-1]:.4f}')

    # Plot training and validation loss
    print("Name: Annapureddy kavya")
    print("Register Number: 212225240011 ")
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, num_epochs + 1), train_losses, label='Train Loss', marker='o')
    plt.plot(range(1, num_epochs + 1), val_losses, label='Validation Loss', marker='s')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.show()
    return train_losses, val_losses
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
train_losses, val_losses = train_model(
    model,
    train_loader,
    test_loader,
    num_epochs=10
)
def test_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = correct / total
    print(f'Test Accuracy: {accuracy:.4f}')

    # Compute confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    print("Name: Annapureddy kavya")
    print("Register Number: 212225240011")
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=train_dataset.classes, yticklabels=train_dataset.classes)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()

    # Print classification report
    print("Name:Annapureddy kavya")
    print("Register Number:212225240011")
    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=train_dataset.classes))

test_model(model, test_loader)
def predict_image(model, image_index, dataset):
    model.eval()
    image, label = dataset[image_index]
    with torch.no_grad():
        image_tensor = image.unsqueeze(0).to(device)
        output = model(image_tensor)

        # Apply sigmoid to get probability, threshold at 0.5
        prob = torch.sigmoid(output)
        predicted = (prob > 0.5).int().item()


    class_names = class_names = dataset.classes
    # Display the image
    image_to_display = transforms.ToPILImage()(image)
    plt.figure(figsize=(4, 4))
    plt.imshow(image_to_display)
    plt.title(f'Actual: {class_names[label]}\nPredicted: {class_names[predicted]}')
    plt.axis("off")
    plt.show()

    print(f'Actual: {class_names[label]}, Predicted: {class_names[predicted]}')
def predict_image(model, image_index, dataset):
  model.eval()
  image, label = dataset[image_index]
  image = image.unsqueeze(0).to(device)
  with torch.no_grad():
    outputs = model(image)
    predicted = torch.argmax(outputs, dim=1).item()
  print("Actual Label:", label)
  print("Predicted Label:", predicted)
#Example Prediction
predict_image(model, image_index=25, dataset=test_dataset)
```

### OUTPUT
<img width="385" height="631" alt="image" src="https://github.com/user-attachments/assets/7e81146d-faa3-4013-a955-9567000b5299" />
<img width="337" height="645" alt="image" src="https://github.com/user-attachments/assets/c824b1d4-7af4-49ab-bc71-71ce4a0cb38b" />

## Training Loss, Validation Loss Vs Iteration Plot

<img width="482" height="482" alt="image" src="https://github.com/user-attachments/assets/72f3a876-4736-49cc-92d7-e2f13b73520e" />


## Confusion Matrix
<img width="570" height="532" alt="image" src="https://github.com/user-attachments/assets/9ab09e9a-92d4-4980-bc34-6c146da371c0" />


## Classification Report
<img width="437" height="202" alt="image" src="https://github.com/user-attachments/assets/0e45b957-4619-4827-9f1c-76c9c0a02629" />


### New Sample Data Prediction
<img width="937" height="252" alt="image" src="https://github.com/user-attachments/assets/a46822ce-25e3-47c3-b5dd-ae92537acbc9" />
<img width="167" height="42" alt="image" src="https://github.com/user-attachments/assets/14a2c902-2d7a-4153-be9c-26f3b58040f9" />

## RESULT
Include your result here
